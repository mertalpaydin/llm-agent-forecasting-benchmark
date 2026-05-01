"""
Shared utilities used by all scenario run_scenario() functions.

Public helpers
--------------
build_local_single_agent_graph()  — compile a standard agent→tools→grace graph
make_single_agent_state()         — zero-filled initial state dict
run_local_scenario()              — full runner for scenarios 01-06
run_gemini_scenario()             — full runner for scenarios 07-10
print_scenario_summary()          — timing table + RMSE
save_results()                    — persist JSON to results/
build_return_dict()               — standard return dict for comparison table
audit_identity_leaks()            — warn if agent outputs dataset identity terms
make_grace_nodes()                — grace_warn + grace_final node factories
"""
import json
import time
from pathlib import Path
from typing import Optional

from langgraph.graph import StateGraph, END

from src.config import RESULTS_DIR, ROOT
from src.evaluation.result_format import extract_result, format_result_summary
from src.evaluation.metrics import compute_rmse, compare_to_baseline
from src.logging_utils import log_step, log_verbose, relative_path


# ---------------------------------------------------------------------------
# Identity audit
# ---------------------------------------------------------------------------
IDENTITY_TERMS = ["beijing", "pm2.5", "pm25", "pollution", "air quality", "china"]


def audit_identity_leaks(messages: list, scenario_name: str) -> None:
    """Warn if any agent message contains dataset-identifying terms."""
    leaks = []
    for msg in messages:
        content = (msg.content or "").lower()
        for term in IDENTITY_TERMS:
            if term in content:
                leaks.append((msg.type, term))
    if leaks:
        log_step(f"\n[!] [{scenario_name}] Identity leak detected:")
        for msg_type, term in leaks:
            log_step(f"    '{term}' found in {msg_type} message")


# ---------------------------------------------------------------------------
# Grace turns — 2-step warning pattern
# ---------------------------------------------------------------------------
GRACE_WARN_PROMPT = (
    "[WARNING] You have 2 turns remaining. Execute your LAST code block now "
    "(e.g., fit model and generate predictions). "
    "The NEXT turn must be JSON output only -- no more code."
)

GRACE_FINAL_PROMPT = (
    "[FINAL TURN] Output your predictions in JSON format NOW. "
    "No more code execution. Even partial predictions are acceptable. "
    'Use the required JSON schema: {"status": "complete", "model_description": "...", '
    '"predictions": [...], "n_predictions": N}'
)

# Backward-compat alias
GRACE_PROMPT = GRACE_FINAL_PROMPT


def make_grace_nodes(state_class):
    """
    Return (grace_warn_node, grace_final_node) for use in a LangGraph workflow.
    grace_final sets current_step='grace_final' so should_continue can END
    unconditionally after the agent's last response.
    """
    from langchain_core.messages import HumanMessage

    def grace_warn_node(state):
        return {"messages": [HumanMessage(content=GRACE_WARN_PROMPT)]}

    def grace_final_node(state):
        return {
            "messages":     [HumanMessage(content=GRACE_FINAL_PROMPT)],
            "current_step": "grace_final",
        }

    return grace_warn_node, grace_final_node


# ---------------------------------------------------------------------------
# Graph factory — standard single-agent topology
# ---------------------------------------------------------------------------

def build_local_single_agent_graph(state_class, agent_node, tool_node, max_iterations):
    """
    Compile the standard agent→tools→grace loop graph.

    Topology:
      START → agent ──[should_continue]──► tools → agent
                                        ├──► grace_warn → agent
                                        ├──► grace_final → agent → END
                                        └──► END

    Parameters
    ----------
    state_class     : AgentState or AgentStateMemory
    agent_node      : LangGraph-compatible callable
    tool_node       : ToolNode instance
    max_iterations  : int — grace_warn fires at max-2, grace_final at max-1
    """
    grace_warn_node, grace_final_node = make_grace_nodes(state_class)

    def should_continue(state):
        messages = state.get("messages", [])
        if not messages:
            return END
        it   = state.get("iteration_count", 0)
        step = state.get("current_step", "")
        last = messages[-1]

        if step == "grace_final":
            return END
        if it >= max_iterations - 1:
            return "grace_final"
        if it >= max_iterations - 2:
            return "grace_warn"
        if hasattr(last, "tool_calls") and last.tool_calls:
            return "tools"
        return END

    workflow = StateGraph(state_class)
    workflow.add_node("agent",       agent_node)
    workflow.add_node("tools",       tool_node)
    workflow.add_node("grace_warn",  grace_warn_node)
    workflow.add_node("grace_final", grace_final_node)
    workflow.set_entry_point("agent")
    workflow.add_conditional_edges(
        "agent", should_continue,
        {"tools": "tools", "grace_warn": "grace_warn",
         "grace_final": "grace_final", END: END},
    )
    workflow.add_edge("tools",       "agent")
    workflow.add_edge("grace_warn",  "agent")
    workflow.add_edge("grace_final", "agent")
    return workflow.compile()


# ---------------------------------------------------------------------------
# Initial state factory
# ---------------------------------------------------------------------------

def make_single_agent_state(state_class, initial_message: str, max_iterations: int) -> dict:
    """
    Return a zero-filled initial state dict for a single-agent scenario.

    Works for both AgentState (history) and AgentStateMemory (self-memory).
    """
    from langchain_core.messages import HumanMessage
    from src.state import AgentState

    base = {
        "messages":        [HumanMessage(content=initial_message)],
        "plan":            "",
        "current_step":    "",
        "code_output":     "",
        "errors":          "",
        "agent_memory":    "",
        "step_timings":    {},
        "step_outputs":    {},
        "predictions":     None,
        "rmse":            None,
        "iteration_count": 0,
        "max_iterations":  max_iterations,
    }
    # AgentState has token budget fields; AgentStateMemory does not
    if state_class is AgentState:
        base["tokens_used"]      = 0
        base["tokens_remaining"] = 0
    return base


# ---------------------------------------------------------------------------
# Full scenario runner for local-model single-agent scenarios
# ---------------------------------------------------------------------------

_DEFAULT_INITIAL_MSG = (
    "The dataset is pre-loaded as `df`. "
    "Start by running print(df.shape) and print(df.dtypes) to understand the data, "
    "then proceed step by step."
)


def run_local_scenario(
    scenario_id: str,
    scenario_name: str,
    model_path,
    model_label: str,
    use_self_memory: bool,
    max_iterations: int,
    baseline: dict,
    architecture: str = "Single agent",
    eda_preloaded: bool = False,
    initial_message: Optional[str] = None,
) -> dict:
    """
    Full runner for local-model single-agent scenarios (01–04, 11–12).

    Handles: log open/close, namespace reset, model load, graph build,
    invocation, RMSE evaluation, identity audit, summary print, result save.

    Parameters
    ----------
    scenario_id     : "01", "02", etc. — used for log/result filenames
    scenario_name   : human-readable name for summary header
    model_path      : Path to .gguf file (MODEL_E2B or MODEL_E4B)
    model_label     : short label for step headers, e.g. "Gemma-4-E2B"
    use_self_memory : True → AgentStateMemory + <memory> block mode
    max_iterations  : total iteration budget (grace fires at max-1 and max-2)
    baseline        : dict from compute_baseline()
    architecture    : string for the return dict (e.g. "Single agent | History")
    eda_preloaded   : if True, pre-compute EDA and inject into initial message;
                      also disables EDA tools (agent has the data overview already)
    initial_message : override the default initial trigger message
    """
    from langgraph.prebuilt import ToolNode
    from src.state import AgentState, AgentStateMemory
    from src.agents.local_agent import make_local_agent_node
    from src.tools.code_executor import reset_namespace, get_executor_tool
    from src.tools.eda_tools import EDA_TOOLS
    from src.logging_utils import open_scenario_log, close_scenario_log

    state_class = AgentStateMemory if use_self_memory else AgentState

    log_path = open_scenario_log(scenario_id, RESULTS_DIR)
    try:
        log_step(f"\n{'*' * 70}")
        log_step(f"STARTING {scenario_name}")
        log_step(f"Log: {relative_path(log_path)}")
        log_step(f"{'*' * 70}\n")

        # ── EDA pre-compute (scenarios 11, 12) ───────────────────────────────
        if eda_preloaded:
            from src.tools.eda_precompute import compute_eda_context
            log_step(f"[{scenario_id}] Pre-computing EDA context …")
            eda_context = compute_eda_context()
            msg = f"[DATA OVERVIEW — skip EDA, go straight to modelling]\n\n{eda_context}"
            log_step(f"[{scenario_id}] EDA context: {len(eda_context)} chars injected.")
        else:
            msg = initial_message or _DEFAULT_INITIAL_MSG

        # ── Build model + tools + graph ───────────────────────────────────────
        reset_namespace()
        agent_node, n_ctx = make_local_agent_node(
            model_path=model_path,
            model_label=model_label,
            use_self_memory=use_self_memory,
        )
        python_repl = get_executor_tool()
        tools       = [python_repl] if eda_preloaded else [python_repl] + EDA_TOOLS
        tool_node   = ToolNode(tools)

        graph = build_local_single_agent_graph(state_class, agent_node, tool_node, max_iterations)
        initial_state = make_single_agent_state(state_class, msg, max_iterations)

        # ── Invoke ────────────────────────────────────────────────────────────
        t0          = time.time()
        final_state = graph.invoke(initial_state)
        total_time  = time.time() - t0

        # ── Evaluate ─────────────────────────────────────────────────────────
        from langchain_core.messages import AIMessage
        all_content = "\n".join(
            (m.content or "") for m in final_state["messages"]
            if isinstance(m, AIMessage)
        )
        result_json = extract_result(all_content)
        rmse_result = None
        if result_json and result_json.get("status") == "complete":
            preds = result_json.get("predictions", [])
            if preds:
                rmse_result = compute_rmse(
                    y_true=baseline["y_valid_rolled"],
                    y_pred=preds,
                    normalizer=baseline.get("pm25_scaler"),
                )

        audit_identity_leaks(final_state["messages"], scenario_name)
        print_scenario_summary(scenario_name, total_time, final_state, rmse_result, baseline["rmse_normalized"])

        ret = build_return_dict(
            scenario_name, str(Path(model_path).name), architecture, "—",
            total_time, final_state, rmse_result, baseline["rmse_normalized"], result_json,
        )
        save_results(scenario_id, ret)
        return ret

    finally:
        close_scenario_log()


def run_gemini_agent(graph, baseline: dict, task_prompt: str, max_iterations: int, scenario_name: str):

    from src.state import AgentState
    from langchain_core.messages import HumanMessage, AIMessage
    from src.config import GEMINI_TOKEN_BUDGET

    initial_state: AgentState = {
        "messages":        [HumanMessage(content=task_prompt)],
        "plan":            "",
        "current_step":    "",
        "code_output":     "",
        "errors":          "",
        "agent_memory":    "",
        "step_timings":    {},
        "step_outputs":    {},
        "predictions":     None,
        "rmse":            None,
        "tokens_used":     0,
        "tokens_remaining": GEMINI_TOKEN_BUDGET,
        "iteration_count": 0,
        "max_iterations":  max_iterations,
    }

    t0 = time.time()
    final_state = graph.invoke(initial_state)
    total_time  = time.time() - t0

    all_content = "\n".join(
        (m.content or "") for m in final_state["messages"]
        if isinstance(m, AIMessage)
    )
    result_json = extract_result(all_content)
    rmse_result = None
    if result_json and result_json.get("status") == "complete":
        preds = result_json.get("predictions", [])
        if preds:
            rmse_result = compute_rmse(
                y_true=baseline["y_valid_rolled"],
                y_pred=preds,
                normalizer=baseline.get("pm25_scaler"),
            )

    audit_identity_leaks(final_state["messages"], scenario_name)
    print_scenario_summary(scenario_name, total_time, final_state, rmse_result, baseline["rmse_normalized"])

    return final_state, rmse_result, result_json, total_time

def run_single_gemini_scenario(
        baseline: dict,
        scenario_id: str,
        scenario_name: str,
        max_iterations: int = 15,
        thinking_level: str="high",
) -> dict:

    import time
    from langgraph.graph import StateGraph, END
    from langgraph.prebuilt import ToolNode
    from langchain_core.messages import HumanMessage, AIMessage

    from src.config import GEMINI_MODEL_ID, GEMINI_TOKEN_BUDGET, TASK_PROMPT, RESULTS_DIR
    from src.state import AgentState
    from src.budget_tracker import GeminiBudgetTracker
    from src.agents.gemini_agent import make_gemini_agent_node
    from src.tools.code_executor import reset_namespace, get_executor_tool
    from src.tools.eda_tools import EDA_TOOLS
    from src.evaluation.result_format import extract_result
    from src.evaluation.metrics import compute_rmse
    from src.logging_utils import open_scenario_log, close_scenario_log, log_step, relative_path

    ROLE_INSTRUCTIONS = f"""\
    You are a Data Scientist working autonomously on a time series forecasting problem.
    
    {TASK_PROMPT}
    
    Use python_repl to execute all code. Use the EDA tools first to understand the data,
    then proceed to cleaning, feature engineering, model training, and prediction output.
    """

    log_path = open_scenario_log(scenario_id, RESULTS_DIR)
    try:
        log_step(f"\n{'*'*70}")
        log_step(f"STARTING {scenario_name}")
        log_step(f"Log: {relative_path(log_path)}")
        log_step(f"{'*'*70}\n")

        reset_namespace()
        tracker     = GeminiBudgetTracker(GEMINI_TOKEN_BUDGET)
        python_repl = get_executor_tool()
        all_tools   = [python_repl] + EDA_TOOLS
        tool_node   = ToolNode(all_tools)

        agent_node = make_gemini_agent_node(
            role="Data Scientist",
            role_instructions=ROLE_INSTRUCTIONS,
            tracker=tracker,
            tools=all_tools,
            thinking_level=thinking_level,
            bind_tools=True,
        )

        grace_warn_node, grace_final_node = make_grace_nodes(AgentState)

        def should_continue(state: AgentState):
            messages = state.get("messages", [])
            if not messages:
                return END
            it   = state.get("iteration_count", 0)
            step = state.get("current_step", "")
            last = messages[-1]

            if tracker.is_exhausted():
                return END
            if step == "grace_final":
                return END
            if it >= max_iterations - 1:
                return "grace_final"
            if it >= max_iterations - 2:
                return "grace_warn"
            if hasattr(last, "tool_calls") and last.tool_calls:
                return "tools"
            return END

        workflow = StateGraph(AgentState)
        workflow.add_node("agent",       agent_node)
        workflow.add_node("tools",       tool_node)
        workflow.add_node("grace_warn",  grace_warn_node)
        workflow.add_node("grace_final", grace_final_node)
        workflow.set_entry_point("agent")
        workflow.add_conditional_edges(
            "agent", should_continue,
            {"tools": "tools", "grace_warn": "grace_warn",
             "grace_final": "grace_final", END: END},
        )
        workflow.add_edge("tools",       "agent")
        workflow.add_edge("grace_warn",  "agent")
        workflow.add_edge("grace_final", "agent")
        graph = workflow.compile()

        final_state, rmse_result, result_json, total_time = run_gemini_agent(
            graph, baseline, TASK_PROMPT, max_iterations, scenario_name
        )

        ret = build_return_dict(
            scenario_name, GEMINI_MODEL_ID, "single_agent", thinking_level,
            total_time, final_state, rmse_result, baseline["rmse_normalized"], result_json,
        )
        save_results(scenario_id, ret)
        return ret

    finally:
        close_scenario_log()

def run_multi_gemini_scenario(
        baseline: dict,
        scenario_id: str,
        scenario_name: str,
        max_iterations: int = 15,
        thinking_level_planner: str="high",
        thinking_level_coder: str="high",
        thinking_level_reviewer: str="high",
) -> dict:
    import time
    from langgraph.graph import StateGraph, END
    from langgraph.prebuilt import ToolNode
    from langchain_core.messages import HumanMessage, AIMessage

    from src.config import GEMINI_MODEL_ID, GEMINI_TOKEN_BUDGET, TASK_PROMPT, RESULTS_DIR
    from src.state import AgentState
    from src.budget_tracker import GeminiBudgetTracker
    from src.agents.gemini_agent import make_gemini_agent_node
    from src.tools.code_executor import reset_namespace, get_executor_tool
    from src.tools.eda_tools import EDA_TOOLS
    from src.evaluation.result_format import extract_result
    from src.evaluation.metrics import compute_rmse
    from src.logging_utils import open_scenario_log, close_scenario_log, log_step, relative_path

    PLANNER_INSTRUCTIONS = f"""\
    You are the Planner in a Data Science pipeline.
    Your job: create a clear, numbered, step-by-step plan for the analysis.
    Think carefully and deeply before writing your plan.
    
    {TASK_PROMPT}
    
    Rules:
    - Write a numbered list of steps covering: EDA → cleaning → feature engineering
      → train/valid split → model training → predictions
    - Do NOT write any code. Only plan.
    - End your response with: PLAN_READY
    """

    CODER_INSTRUCTIONS = """\
    You are the Coder in a Data Science pipeline.
    Execute the plan efficiently — no need for lengthy reasoning, just write and run clean code.
    
    Rules:
    - Execute ONE step at a time using python_repl.
    - Print all intermediate results.
    - End each step response with: STEP_DONE
    - When all steps are complete with predictions output in JSON: ALL_COMPLETE
    """

    REVIEWER_INSTRUCTIONS = """\
    You are the Reviewer in a Data Science pipeline.
    Review the Coder's output methodically.
    
    Rules:
    - If the step output is correct and complete: APPROVED
    - If there are errors or gaps: describe the fix concisely
    - If the full pipeline is complete with predictions in JSON: ALL_COMPLETE
    - Do NOT write any code.
    """

    log_path = open_scenario_log(scenario_id, RESULTS_DIR)
    try:
        log_step(f"\n{'*'*70}")
        log_step(f"STARTING {scenario_name}")
        log_step(f"Log: {relative_path(log_path)}")
        log_step(f"{'*'*70}\n")

        reset_namespace()
        tracker     = GeminiBudgetTracker(GEMINI_TOKEN_BUDGET)
        python_repl = get_executor_tool()
        all_tools   = [python_repl] + EDA_TOOLS
        tool_node   = ToolNode(all_tools)

        planner_node  = make_gemini_agent_node(
            "Planner",  PLANNER_INSTRUCTIONS,  tracker, [],
            thinking_level=thinking_level_planner, thinking_budget=8192, bind_tools=False
        )
        coder_node    = make_gemini_agent_node(
            "Coder",    CODER_INSTRUCTIONS,    tracker, all_tools,
            thinking_level=thinking_level_coder, thinking_budget=8192, bind_tools=True
        )
        reviewer_node = make_gemini_agent_node(
            "Reviewer", REVIEWER_INSTRUCTIONS, tracker, [],
            thinking_level=thinking_level_reviewer, thinking_budget=8192, bind_tools=False
        )

        grace_warn_node, grace_final_node = make_grace_nodes(AgentState)

        # ── Routing ──────────────────────────────────────────────────────────
        def route_after_coder(state: AgentState):
            messages = state.get("messages", [])
            if not messages:
                return END
            last = messages[-1]
            if tracker.is_exhausted():
                return END
            if hasattr(last, "tool_calls") and last.tool_calls:
                return "tools"
            content = (last.content or "").upper()
            if "ALL_COMPLETE" in content:
                return END
            return "reviewer"

        def route_after_reviewer(state: AgentState):
            messages = state.get("messages", [])
            if not messages:
                return END
            it   = state.get("iteration_count", 0)
            step = state.get("current_step", "")
            content = (messages[-1].content or "").upper()

            if tracker.is_exhausted():
                return END
            if "ALL_COMPLETE" in content:
                return END
            if step == "grace_final":
                return END
            if it >= max_iterations - 1:
                return "grace_final"
            if it >= max_iterations - 2:
                return "grace_warn"
            return "coder"

        workflow = StateGraph(AgentState)
        workflow.add_node("planner",     planner_node)
        workflow.add_node("coder",       coder_node)
        workflow.add_node("tools",       tool_node)
        workflow.add_node("reviewer",    reviewer_node)
        workflow.add_node("grace_warn",  grace_warn_node)
        workflow.add_node("grace_final", grace_final_node)

        workflow.set_entry_point("planner")
        workflow.add_edge("planner", "coder")
        workflow.add_conditional_edges(
            "coder", route_after_coder,
            {"tools": "tools", "reviewer": "reviewer", END: END},
        )
        workflow.add_edge("tools", "coder")
        workflow.add_conditional_edges(
            "reviewer", route_after_reviewer,
            {"coder": "coder", "grace_warn": "grace_warn",
             "grace_final": "grace_final", END: END},
        )
        workflow.add_edge("grace_warn",  "coder")
        workflow.add_edge("grace_final", "coder")
        graph = workflow.compile()

        final_state, rmse_result, result_json, total_time = run_gemini_agent(
            graph, baseline, TASK_PROMPT, max_iterations, scenario_name
        )

        ret = build_return_dict(
            scenario_name, GEMINI_MODEL_ID, "planner_coder_reviewer",
            f"P={thinking_level_planner}, C={thinking_level_coder}, R={thinking_level_reviewer}",
            total_time, final_state, rmse_result, baseline["rmse_normalized"], result_json,
        )
        save_results(scenario_id, ret)
        return ret

    finally:
        close_scenario_log()

def run_hybrid_gemini_scenario(
        baseline: dict,
        scenario_id: str,
        scenario_name: str,
        max_iterations: int = 15,
        thinking_level_planner: str="high",
        thinking_level_reviewer: str="medium",
) -> dict:
    import time
    from langgraph.graph import StateGraph, END
    from langgraph.prebuilt import ToolNode
    from langchain_core.messages import HumanMessage, AIMessage

    from src.config import GEMINI_MODEL_ID, GEMINI_TOKEN_BUDGET, TASK_PROMPT, RESULTS_DIR
    from src.state import AgentState
    from src.budget_tracker import GeminiBudgetTracker
    from src.agents.gemini_agent import make_gemini_agent_node
    from src.tools.code_executor import reset_namespace, get_executor_tool
    from src.tools.eda_tools import EDA_TOOLS
    from src.evaluation.result_format import extract_result
    from src.evaluation.metrics import compute_rmse
    from src.logging_utils import open_scenario_log, close_scenario_log, log_step, relative_path
    from src.agents.local_agent import make_local_agent_node
    from src.config import MODEL_E2B
    from src.evaluation.result_format import RESULT_SCHEMA_INSTRUCTIONS

    PLANNER_INSTRUCTIONS = f"""\
    You are the Planner coordinating a hybrid AI Data Science pipeline.
    A local language model will execute your instructions as code.
    
    {TASK_PROMPT}
    
    Rules:
    - Output a single, concise instruction for the NEXT step only.
      (e.g. "Load the dataset and print shape, dtypes, and first 5 rows.")
    - Be specific enough that a code-writing model can implement it directly.
    - Do NOT write code yourself. Only instruct.
    - Track progress in your response by prefixing with the step number.
    - When you believe all steps are complete, output: PIPELINE_COMPLETE
    """

    REVIEWER_INSTRUCTIONS = """\
    You are the Reviewer in a hybrid Data Science pipeline.
    A local model executed code; you are reviewing the output.
    
    Rules:
    - If the output is correct and the step is complete: APPROVED
    - If there are errors or the step is incomplete: describe what needs fixing (1-2 sentences)
    - If the entire pipeline is complete and predictions have been output in JSON: ALL_COMPLETE
    - Do NOT write code.
    """

    log_path = open_scenario_log(scenario_id, RESULTS_DIR)
    try:
        log_step(f"\n{'*'*70}")
        log_step(f"STARTING {scenario_name}")
        log_step(f"Log: {relative_path(log_path)}")
        log_step(f"{'*'*70}\n")

        reset_namespace()
        tracker     = GeminiBudgetTracker(GEMINI_TOKEN_BUDGET)
        python_repl = get_executor_tool()
        all_tools   = [python_repl] + EDA_TOOLS
        tool_node   = ToolNode(all_tools)

        planner_node  = make_gemini_agent_node("Planner",  PLANNER_INSTRUCTIONS,  tracker, [], thinking_level=thinking_level_planner,  thinking_budget=8192, bind_tools=False)
        reviewer_node = make_gemini_agent_node("Reviewer", REVIEWER_INSTRUCTIONS, tracker, [], thinking_level=thinking_level_reviewer, thinking_budget=8192, bind_tools=False)

        raw_local_node, n_ctx = make_local_agent_node(
            model_path=MODEL_E2B,
            model_label="Gemma-4-E2B-Coder",
            use_self_memory=False,
        )

        def local_coder_wrapper(state: AgentState) -> dict:
            """Pass only the latest planner instruction to the local model."""
            messages = state.get("messages", [])
            instruction = ""
            for msg in reversed(messages):
                if isinstance(msg, AIMessage) and msg.content:
                    instruction = msg.content
                    break
            if not instruction:
                for msg in reversed(messages):
                    if isinstance(msg, HumanMessage):
                        instruction = msg.content or ""
                        break

            tool_output = ""
            for msg in reversed(messages):
                if hasattr(msg, "type") and msg.type == "tool":
                    tool_output = f"\n[Previous tool output]:\n{msg.content}"
                    break

            coder_prompt = (
                f"Instruction from Planner:\n{instruction}\n"
                f"{tool_output}\n\n"
                f"Write Python code to complete this step. Print all outputs.\n\n"
                f"{RESULT_SCHEMA_INSTRUCTIONS}"
            )

            minimal_state = {**state, "messages": [HumanMessage(content=coder_prompt)]}
            return raw_local_node(minimal_state)

        grace_warn_node, grace_final_node = make_grace_nodes(AgentState)

        # ── Routing ──────────────────────────────────────────────────────────
        def route_after_local_coder(state: AgentState):
            messages = state.get("messages", [])
            if not messages:
                return END
            last = messages[-1]
            if tracker.is_exhausted():
                return END
            if hasattr(last, "tool_calls") and last.tool_calls:
                return "tools"
            content = (last.content or "").upper()
            if "ALL_COMPLETE" in content:
                return END
            return "reviewer"

        def route_after_reviewer(state: AgentState):
            messages = state.get("messages", [])
            if not messages:
                return END
            it   = state.get("iteration_count", 0)
            step = state.get("current_step", "")
            content = (messages[-1].content or "").upper()

            if tracker.is_exhausted():
                return END
            if "ALL_COMPLETE" in content or "PIPELINE_COMPLETE" in content:
                return END
            if step == "grace_final":
                return END
            if it >= max_iterations - 1:
                return "grace_final"
            if it >= max_iterations - 2:
                return "grace_warn"
            return "planner"

        workflow = StateGraph(AgentState)
        workflow.add_node("planner",      planner_node)
        workflow.add_node("local_coder",  local_coder_wrapper)
        workflow.add_node("tools",        tool_node)
        workflow.add_node("reviewer",     reviewer_node)
        workflow.add_node("grace_warn",   grace_warn_node)
        workflow.add_node("grace_final",  grace_final_node)

        workflow.set_entry_point("planner")
        workflow.add_edge("planner", "local_coder")
        workflow.add_conditional_edges(
            "local_coder", route_after_local_coder,
            {"tools": "tools", "reviewer": "reviewer", END: END},
        )
        workflow.add_edge("tools", "local_coder")
        workflow.add_conditional_edges(
            "reviewer", route_after_reviewer,
            {"planner": "planner", "grace_warn": "grace_warn",
             "grace_final": "grace_final", END: END},
        )
        workflow.add_edge("grace_warn",  "local_coder")
        workflow.add_edge("grace_final", "local_coder")
        graph = workflow.compile()

        final_state, rmse_result, result_json, total_time = run_gemini_agent(
            graph, baseline, TASK_PROMPT, max_iterations, scenario_name
        )

        ret = build_return_dict(
            scenario_name,
            f"{GEMINI_MODEL_ID} + {Path(MODEL_E2B).name}",
            "hybrid_planner_local_coder_reviewer",
            f"P={thinking_level_planner}, C=local, R={thinking_level_reviewer}",
            total_time, final_state, rmse_result, baseline["rmse_normalized"], result_json,
        )
        save_results(scenario_id, ret)
        return ret

    finally:
        close_scenario_log()

# ---------------------------------------------------------------------------
# Summary printing
# ---------------------------------------------------------------------------

def print_scenario_summary(
    scenario_name: str,
    total_time: float,
    final_state: dict,
    rmse_result: Optional[dict],
    baseline_rmse: float,
) -> None:
    sep = "#" * 70
    log_step(f"\n{sep}")
    log_step(f"SCENARIO: {scenario_name}")
    log_step(f"Total time: {total_time:.1f}s")

    timings = final_state.get("step_timings", {})
    if timings:
        log_step("\nPer-step timings:")
        for step, t in timings.items():
            log_step(f"  {step}: {t:.2f}s")

    log_step(f"\nEvaluation:")
    log_step(f"  Baseline RMSE (DummyRegressor, normalized): {baseline_rmse:.4f}")

    if rmse_result:
        agent_rmse = rmse_result.get("rmse_normalized")
        orig_rmse  = rmse_result.get("rmse_original_scale", "N/A")
        n_samples  = rmse_result.get("n_samples_used", "?")
        comparison = compare_to_baseline(agent_rmse, baseline_rmse) if agent_rmse else {}

        log_step(f"  Agent RMSE (normalized):                    {agent_rmse:.4f}")
        log_step(f"  Agent RMSE (original scale):                {orig_rmse}")
        log_step(f"  Samples compared:                           {n_samples}")
        if comparison:
            sign = "v" if comparison["direction"] == "better" else "^"
            log_step(f"  vs. Baseline:                               "
                     f"{comparison['vs_baseline_pct']:+.1f}% {sign}")
        if rmse_result.get("length_mismatch"):
            log_step("  [!] Length mismatch — predictions truncated to shorter length")
    else:
        log_step("  Agent RMSE: N/A (no valid predictions extracted)")

    tokens_used = final_state.get("tokens_used", 0)
    if tokens_used:
        log_step(f"\n  Tokens used: {tokens_used:,}")

    log_step(sep + "\n")


# ---------------------------------------------------------------------------
# Result persistence
# ---------------------------------------------------------------------------

def save_results(scenario_id: str, results: dict) -> None:
    """Save scenario result dict to results/scenario_NN_results.json."""
    path = RESULTS_DIR / f"scenario_{scenario_id}_results.json"
    to_save = {k: v for k, v in results.items() if k != "y_valid_rolled"}
    if "predictions" in to_save and isinstance(to_save["predictions"], list):
        to_save["predictions_preview"] = to_save.pop("predictions")[:20]
    try:
        with open(path, "w") as f:
            json.dump(to_save, f, indent=2, default=str)
        log_step(f"[results] Saved to {relative_path(path)}")
    except Exception as e:
        log_step(f"[results] Could not save: {e}")


# ---------------------------------------------------------------------------
# Standard return dict builder
# ---------------------------------------------------------------------------

def build_return_dict(
    scenario_name: str,
    model: str,
    architecture: str,
    thinking: str,
    total_time: float,
    final_state: dict,
    rmse_result: Optional[dict],
    baseline_rmse: float,
    result_json: Optional[dict],
) -> dict:
    agent_rmse = rmse_result.get("rmse_normalized") if rmse_result else None
    orig_rmse  = rmse_result.get("rmse_original_scale") if rmse_result else None
    comparison = compare_to_baseline(agent_rmse, baseline_rmse) if agent_rmse else {}

    return {
        "scenario":            scenario_name,
        "model":               model,
        "architecture":        architecture,
        "thinking":            thinking,
        "total_time_s":        round(total_time, 2),
        "tokens_used":         final_state.get("tokens_used", 0),
        "iterations":          final_state.get("iteration_count", 0),
        "rmse_normalized":     agent_rmse,
        "rmse_original_scale": orig_rmse,
        "vs_baseline_pct":     comparison.get("vs_baseline_pct"),
        "status":              (result_json or {}).get("status", "no_output"),
        "model_description":   (result_json or {}).get("model_description", ""),
        "predictions":         (result_json or {}).get("predictions", []),
    }