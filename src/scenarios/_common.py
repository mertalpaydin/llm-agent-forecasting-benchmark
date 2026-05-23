"""
Shared utilities used by all scenario run_scenario() functions.

Public helpers
--------------
build_local_single_agent_graph()  -- compile a standard agent->tools->grace graph
make_single_agent_state()         -- zero-filled initial state dict
run_local_scenario()              -- full runner for scenarios 01-06
run_single_gemini_scenario()      -- full runner for single-agent Gemini scenarios 07-09
run_multi_gemini_scenario()       -- full runner for Planner->Coder->Reviewer scenario 10
print_scenario_summary()          -- timing table + RMSE + cost
save_results()                    -- persist JSON to results/
build_return_dict()               -- standard return dict for comparison table
make_grace_nodes()                -- grace_warn + grace_final node factories
"""
import json
import time
from pathlib import Path
from typing import Optional

from langgraph.graph import StateGraph, END

from src.config import RESULTS_DIR, ROOT
from src.evaluation.result_format import extract_result, format_result_summary
from src.evaluation.metrics import compute_rmse, compute_rmse_auto_scale, compare_to_baseline
from src.logging_utils import log_step, log_verbose, relative_path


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


# ---------------------------------------------------------------------------
# Content-normalization helpers
# ---------------------------------------------------------------------------

def _normalize_content(c) -> str:
    """Coerce AIMessage.content (str or list of content parts) to a plain string.

    Gemini sometimes returns content as a list of dicts (e.g. when a response
    contains both text and tool-call parts).  Joining such a list with str.join
    raises TypeError; this helper flattens it safely.
    """
    if isinstance(c, list):
        return " ".join(
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in c
        )
    return c or ""


def _get_last_tool_output_from_state(state: dict) -> str:
    """Return the content of the most recent ToolMessage in state['messages'], or ''."""
    from langchain_core.messages import ToolMessage
    for msg in reversed(state.get("messages", [])):
        if isinstance(msg, ToolMessage):
            return msg.content or ""
    return ""


def make_grace_nodes(state_class):
    """
    Return (grace_warn_node, grace_final_node) for use in a LangGraph workflow.
    grace_final sets current_step='grace_final' so should_continue can END
    unconditionally after the agent's last response.

    Both nodes prepend the most recent tool output to their message so the
    agent can act on its last execution result even after context trimming.
    """
    from langchain_core.messages import HumanMessage

    def grace_warn_node(state):
        last_tool = _get_last_tool_output_from_state(state)
        prefix = f"[Last tool output]\n{last_tool}\n\n" if last_tool else ""
        return {"messages": [HumanMessage(content=prefix + GRACE_WARN_PROMPT)]}

    def grace_final_node(state):
        last_tool = _get_last_tool_output_from_state(state)
        prefix = f"[Last tool output]\n{last_tool}\n\n" if last_tool else ""
        return {
            "messages":     [HumanMessage(content=prefix + GRACE_FINAL_PROMPT)],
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
            # Still allow a final tool call (e.g. to print predictions via python_repl).
            # route_after_tools will END after execution.
            if hasattr(last, "tool_calls") and last.tool_calls:
                return "tools"
            return END
        # Execute pending tool calls before any grace intervention so the agent
        # always receives the execution result (even near the iteration limit).
        if hasattr(last, "tool_calls") and last.tool_calls:
            return "tools"
        if it >= max_iterations - 1:
            return "grace_final"
        if it >= max_iterations - 2:
            return "grace_warn"
        return END

    def route_after_tools(state):
        """Exit immediately after a grace_final tool call, or if output contains the final answer."""
        from langchain_core.messages import ToolMessage
        messages = state.get("messages", [])
        step = state.get("current_step", "")
        it   = state.get("iteration_count", 0)
        for msg in reversed(messages):
            if isinstance(msg, ToolMessage):
                content = msg.content or ""
                if '"status": "complete"' in content or '"status":"complete"' in content:
                    return END
                break
        # After grace_final the agent gets exactly one tool call — always end after it.
        if step == "grace_final":
            return END
        # Enforce the iteration cap even when tool calls are pending.
        # Without this, an agent that always emits a tool call bypasses should_continue's
        # grace checks entirely and loops past max_iterations indefinitely.
        if it >= max_iterations - 1:
            return "grace_final"
        if it >= max_iterations - 2:
            return "grace_warn"
        return "agent"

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
    workflow.add_conditional_edges(
        "tools", route_after_tools,
        {"agent": "agent", "grace_warn": "grace_warn", "grace_final": "grace_final", END: END},
    )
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
        from langchain_core.messages import AIMessage, ToolMessage
        all_content = "\n".join(
            _normalize_content(m.content) for m in final_state["messages"]
            if isinstance(m, (AIMessage, ToolMessage))
        )
        result_json = extract_result(all_content)
        rmse_result = None
        if result_json and result_json.get("status") == "complete":
            preds = result_json.get("predictions", [])
            if preds:
                rmse_result = compute_rmse_auto_scale(preds, baseline)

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
    """
    Invoke a compiled Gemini LangGraph, evaluate predictions, and return results.

    Parameters
    ----------
    graph          : Compiled LangGraph StateGraph (Gemini-backed)
    baseline       : dict from compute_baseline() — supplies y_valid_rolled and pm25_scaler
    task_prompt    : Initial HumanMessage content sent to the graph
    max_iterations : Iteration budget (passed for state initialisation)
    scenario_name  : Human-readable name used in audit and summary logs

    Returns
    -------
    (final_state, rmse_result, result_json, total_time)
    """
    from src.state import AgentState
    from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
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

    from langchain_core.messages import ToolMessage as _ToolMessage
    all_content = "\n".join(
        _normalize_content(m.content) for m in final_state["messages"]
        if isinstance(m, (AIMessage, _ToolMessage))
    )
    result_json = extract_result(all_content)
    rmse_result = None
    if result_json and result_json.get("status") == "complete":
        preds = result_json.get("predictions", [])
        if preds:
            rmse_result = compute_rmse_auto_scale(preds, baseline)

    print_scenario_summary(scenario_name, total_time, final_state, rmse_result, baseline["rmse_normalized"])

    return final_state, rmse_result, result_json, total_time

def run_single_gemini_scenario(
        baseline: dict,
        scenario_id: str,
        scenario_name: str,
        max_iterations: int = 15,
        thinking_level: str = "high",
        model_id: str | None = None,
) -> dict:
    """
    Full runner for a single-agent Gemini scenario (scenarios 07–09).

    Handles: log open/close, namespace reset, graph construction with a single
    Gemini Data Scientist agent, invocation, RMSE evaluation, and result save.

    Parameters
    ----------
    baseline        : dict from compute_baseline() — y_valid_rolled, pm25_scaler, rmse_normalized
    scenario_id     : "07", "08", etc. — used for log/result filenames
    scenario_name   : human-readable name for summary header
    max_iterations  : total iteration budget (grace fires at max-2 / max-1)
    thinking_level  : Gemini thinking mode — "low" | "medium" | "high"

    Returns
    -------
    Standard result dict (see build_return_dict)
    """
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

    resolved_model_id = model_id or GEMINI_MODEL_ID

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
            model_id=resolved_model_id,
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
                if hasattr(last, "tool_calls") and last.tool_calls:
                    return "tools"
                return END
            # Execute pending tool calls before any grace intervention.
            if hasattr(last, "tool_calls") and last.tool_calls:
                return "tools"
            if it >= max_iterations - 1:
                return "grace_final"
            if it >= max_iterations - 2:
                return "grace_warn"
            return END

        def route_after_tools(state: AgentState):
            """Exit immediately after a grace_final tool call, or if output contains the final answer."""
            from langchain_core.messages import ToolMessage
            messages = state.get("messages", [])
            step = state.get("current_step", "")
            it   = state.get("iteration_count", 0)
            for msg in reversed(messages):
                if isinstance(msg, ToolMessage):
                    content = msg.content or ""
                    if '"status": "complete"' in content or '"status":"complete"' in content:
                        return END
                    break
            if step == "grace_final":
                return END
            # Enforce the iteration cap even when tool calls are pending.
            if it >= max_iterations - 1:
                return "grace_final"
            if it >= max_iterations - 2:
                return "grace_warn"
            return "agent"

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
        workflow.add_conditional_edges(
            "tools", route_after_tools,
            {"agent": "agent", "grace_warn": "grace_warn", "grace_final": "grace_final", END: END},
        )
        workflow.add_edge("grace_warn",  "agent")
        workflow.add_edge("grace_final", "agent")
        graph = workflow.compile()

        final_state, rmse_result, result_json, total_time = run_gemini_agent(
            graph, baseline, TASK_PROMPT, max_iterations, scenario_name
        )

        ret = build_return_dict(
            scenario_name, resolved_model_id, "single_agent", thinking_level,
            total_time, final_state, rmse_result, baseline["rmse_normalized"], result_json,
            tracker=tracker,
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
        thinking_level_planner: str = "high",
        thinking_level_coder: str = "minimal",
        thinking_level_reviewer: str = "minimal",
        model_id_planner: str | None = None,
        model_id_coder: str | None = None,
        model_id_reviewer: str | None = None,
) -> dict:
    """
    Full runner for a Planner->Coder->Reviewer Gemini pipeline.

    Architecture:
      Planner runs ONCE and writes a very detailed numbered plan.
      Then: Coder->tools(fixed)->Reviewer->Coder->... loop until PIPELINE_COMPLETE or budget exhausted.

    Parameters
    ----------
    baseline                  : dict from compute_baseline()
    scenario_id               : "10", etc.
    scenario_name             : human-readable name
    max_iterations            : total iteration budget
    thinking_level_planner    : Gemini thinking mode for the Planner agent
    thinking_level_coder      : Gemini thinking mode for the Coder agent
    thinking_level_reviewer   : Gemini thinking mode for the Reviewer agent
    model_id_planner          : Gemini model ID for Planner; defaults to GEMINI_MODEL_ID
    model_id_coder            : Gemini model ID for Coder; defaults to GEMINI_MODEL_ID
    model_id_reviewer         : Gemini model ID for Reviewer; defaults to GEMINI_MODEL_ID

    Returns
    -------
    Standard result dict (see build_return_dict)
    """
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

    resolved_planner  = model_id_planner  or GEMINI_MODEL_ID
    resolved_coder    = model_id_coder    or GEMINI_MODEL_ID
    resolved_reviewer = model_id_reviewer or GEMINI_MODEL_ID

    PLANNER_INSTRUCTIONS = f"""\
You are the Planner in a Data Science multi-agent pipeline.
You run ONCE. Your job is to write the complete step-by-step execution plan.
The Coder will execute it turn by turn; the Reviewer will check each step.

{TASK_PROMPT}

Write a numbered plan that the Coder can execute strictly in order.
Each numbered item should map to ONE python_repl execution.
Be explicit about critical details.
End your response with: PLAN_READY
Do NOT write code. Only plan.
"""

    CODER_INSTRUCTIONS = """\
You are the Coder in a Data Science multi-agent pipeline.
The Planner has already written a detailed numbered plan above. Follow it step by step.

Rules:
- You MUST execute exactly ONE python_repl call per turn. Do not produce empty responses.
- After each tool call, wait for the Reviewer's feedback before proceeding to the next step.
- Print all outputs (shapes, counts, RMSE values) so the Reviewer can assess correctness.
- Predictions must stay in normalized [0, 1] scale -- do NOT inverse-transform.
- Do not re-plan. Execute the next numbered step from the Planner's plan.
- If the Reviewer says APPROVED: execute the NEXT numbered plan step.
- If the Reviewer identifies an error: fix only that error in your next turn.
"""

    REVIEWER_INSTRUCTIONS = """\
You are the Reviewer in a Data Science multi-agent pipeline.
After each Coder tool execution, assess the output briefly and clearly.

Rules:
- Respond with APPROVED if the step succeeded and output looks correct.
  Then state exactly which numbered step from the plan the Coder should do next.
- If there are errors or wrong output: state the issue in 1-2 sentences so the Coder can fix it.
  Include the plan step number the Coder should retry.
- If the full pipeline is done with valid JSON predictions printed (n_predictions ~4257): respond PIPELINE_COMPLETE
- Keep responses SHORT (2-5 sentences maximum).
- Do NOT write code. Do NOT call any tools.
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
            thinking_level=thinking_level_planner,  bind_tools=False,
            model_id=resolved_planner,
        )
        coder_node    = make_gemini_agent_node(
            "Coder",    CODER_INSTRUCTIONS,    tracker, all_tools,
            thinking_level=thinking_level_coder,    bind_tools=True,
            model_id=resolved_coder,
        )
        reviewer_node = make_gemini_agent_node(
            "Reviewer", REVIEWER_INSTRUCTIONS, tracker, [],
            thinking_level=thinking_level_reviewer, bind_tools=False,
            model_id=resolved_reviewer,
        )

        grace_warn_node, grace_final_node = make_grace_nodes(AgentState)

        # -- Routing ----------------------------------------------------------

        def route_after_coder(state: AgentState):
            """Planner ran once. Now: coder->tools (fixed)->reviewer->coder loop."""
            messages = state.get("messages", [])
            if not messages:
                return END
            last = messages[-1]
            if tracker.is_exhausted():
                return END
            step = state.get("current_step", "")
            # Grace-final: allow one last tool call then stop
            if step == "grace_final":
                if hasattr(last, "tool_calls") and last.tool_calls:
                    return "tools"
                return END
            if hasattr(last, "tool_calls") and last.tool_calls:
                return "tools"
            return "reviewer"

        def route_after_reviewer(state: AgentState):
            from langchain_core.messages import ToolMessage
            messages = state.get("messages", [])
            if not messages:
                return END
            it   = state.get("iteration_count", 0)
            step = state.get("current_step", "")
            content = _normalize_content(messages[-1].content).upper()

            if tracker.is_exhausted():
                return END
            if "PIPELINE_COMPLETE" in content or "ALL_COMPLETE" in content:
                return END
            # If predictions already captured in a prior tool message, end here
            for msg in reversed(messages):
                if isinstance(msg, ToolMessage):
                    tc = msg.content or ""
                    if '"status": "complete"' in tc or '"status":"complete"' in tc:
                        return END
                    break
            if step == "grace_final":
                return END
            if it >= max_iterations - 1:
                return "grace_final"
            if it >= max_iterations - 2:
                return "grace_warn"
            return "coder"

        # -- Graph wiring -----------------------------------------------------
        workflow = StateGraph(AgentState)
        workflow.add_node("planner",     planner_node)
        workflow.add_node("coder",       coder_node)
        workflow.add_node("tools",       tool_node)
        workflow.add_node("reviewer",    reviewer_node)
        workflow.add_node("grace_warn",  grace_warn_node)
        workflow.add_node("grace_final", grace_final_node)

        workflow.set_entry_point("planner")
        workflow.add_edge("planner", "coder")                       # Planner runs once -> coder
        workflow.add_conditional_edges(
            "coder", route_after_coder,
            {"tools": "tools", "reviewer": "reviewer", END: END},
        )
        workflow.add_edge("tools", "reviewer")                      # Fixed: coder never loops alone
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

        model_label = resolved_planner
        if resolved_coder != resolved_planner:
            model_label = f"P={resolved_planner} / C+R={resolved_coder}"

        ret = build_return_dict(
            scenario_name, model_label, "planner_coder_reviewer",
            f"P={thinking_level_planner}, C={thinking_level_coder}, R={thinking_level_reviewer}",
            total_time, final_state, rmse_result, baseline["rmse_normalized"], result_json,
            tracker=tracker,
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
    """
    Print a formatted summary of a completed scenario to the log.

    Outputs per-step timings, RMSE (normalised and original scale),
    comparison against the DummyRegressor baseline, and total token usage
    (for Gemini scenarios).  All output goes via log_step().
    """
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
        cost = final_state.get("cost_usd")
        if cost is not None:
            log_step(f"  Cost:        ${cost:.6f}")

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
    tracker=None,
) -> dict:
    """
    Build the standardised result dict used across all scenarios.

    This dict is saved to JSON and collected into the notebook comparison table.
    Fields include scenario metadata, timing, RMSE (normalised + original scale),
    baseline comparison, token usage, cost (if tracker provided), and a preview
    of the raw predictions.
    """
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
        "cost_usd":            tracker.cost_usd if tracker else None,
        "cost_breakdown":      tracker.cost_breakdown() if tracker else {},
        "rmse_normalized":     agent_rmse,
        "rmse_original_scale": orig_rmse,
        "vs_baseline_pct":     comparison.get("vs_baseline_pct"),
        "status":              (result_json or {}).get("status", "no_output"),
        "model_description":   (result_json or {}).get("model_description", ""),
        "predictions":         (result_json or {}).get("predictions", []),
    }