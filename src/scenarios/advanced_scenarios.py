import time
from typing import Optional
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage

from src.config import GEMINI_MODEL_ID, GEMINI_TOKEN_BUDGET, TASK_PROMPT, RESULTS_DIR
from src.state import AgentState
from src.budget_tracker import GeminiBudgetTracker
from src.agents.gemini_agent import make_gemini_agent_node
from src.tools.code_executor import reset_namespace, get_executor_tool
from src.tools.eda_tools import EDA_TOOLS
from src.evaluation.result_format import extract_result
from src.evaluation.metrics import compute_rmse_auto_scale
from src.logging_utils import open_scenario_log, close_scenario_log, log_step, relative_path
from src.scenarios._common import _normalize_content, make_grace_nodes, run_gemini_agent, build_return_dict, save_results

def run_scenario_08(
        baseline: dict,
        scenario_id: str = "08",
        scenario_name: str = "08 \u2014 Iterative Explorer (Fixed S07)",
        max_iterations: int = 25,
        thinking_level_planner: str = "high",
        thinking_level_coder: str = "minimal",
        thinking_level_reviewer: str = "low",
        model_id_planner: str | None = None,
        model_id_coder: str | None = None,
        model_id_reviewer: str | None = None,
) -> dict:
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
- ALWAYS use the `python_repl` tool. If you do not invoke a tool, the pipeline will break.
- After each tool call, wait for the Reviewer's feedback before proceeding to the next step.
- Print all outputs (shapes, counts, RMSE values) so the Reviewer can assess correctness.
- NEVER print the full predictions array (e.g. preds.tolist()). Store in a variable; print only n_predictions and rmse. The framework extracts predictions from the final JSON.
- Do not re-plan. Execute the next numbered step from the Planner's plan.
- If the Reviewer says APPROVED: execute the NEXT numbered plan step.
- If the Reviewer identifies an error: fix only that error in your next turn.
"""

    REVIEWER_INSTRUCTIONS = """\
You are the Reviewer in a Data Science multi-agent pipeline.
After each Coder tool execution, assess the output briefly and clearly.

Rules:
- Respond with APPROVED if the step succeeded and output looks correct. Then state exactly which numbered step from the plan the Coder should do next.
- Reject EMPTY Coder execution blocks. If the Coder provided no tool call and no output, YOU MUST reply with EXACTLY: "REJECTED: you must provide a python_repl tool call to execute the next step. Do not output empty text."
- If there are errors or wrong output: state the issue in 1-2 sentences so the Coder can fix it.
- Prediction count gate: If the final JSON shows n_predictions ≠ 4257, REJECT with: "n_predictions mismatch — re-run the windowing step."
- If the full pipeline is done and final predictions are stored: respond PIPELINE_COMPLETE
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
            role="Planner", role_instructions=PLANNER_INSTRUCTIONS, tracker=tracker, tools=[],
            thinking_level=thinking_level_planner, bind_tools=False,
            model_id=resolved_planner,
        )
        coder_node    = make_gemini_agent_node(
            role="Coder", role_instructions=CODER_INSTRUCTIONS, tracker=tracker, tools=all_tools,
            thinking_level=thinking_level_coder, bind_tools=True,
            model_id=resolved_coder,
        )
        reviewer_node = make_gemini_agent_node(
            role="Reviewer", role_instructions=REVIEWER_INSTRUCTIONS, tracker=tracker, tools=[],
            thinking_level=thinking_level_reviewer, bind_tools=False,
            model_id=resolved_reviewer,
        )

        grace_warn_node, grace_final_node = make_grace_nodes(AgentState)

        def route_after_coder(state: AgentState):
            messages = state.get("messages", [])
            if not messages: return END
            last = messages[-1]
            if tracker.is_exhausted(): return END
            step = state.get("current_step", "")
            if step == "grace_final":
                if hasattr(last, "tool_calls") and last.tool_calls:
                    return "tools"
                return END
            if hasattr(last, "tool_calls") and last.tool_calls:
                return "tools"
            return "reviewer"

        def route_after_reviewer(state: AgentState):
            messages = state.get("messages", [])
            if not messages: return END
            it   = state.get("iteration_count", 0)
            step = state.get("current_step", "")
            content = _normalize_content(messages[-1].content).upper()

            if tracker.is_exhausted(): return END
            if "PIPELINE_COMPLETE" in content or "ALL_COMPLETE" in content:
                return END
            for msg in reversed(messages):
                if isinstance(msg, ToolMessage):
                    tc = msg.content or ""
                    if '"status": "complete"' in tc or '"status":"complete"' in tc:
                        return END
                    break
            if step == "grace_final": return END
            if it >= max_iterations - 1: return "grace_final"
            if it >= max_iterations - 2: return "grace_warn"
            return "coder"

        workflow = StateGraph(AgentState)
        workflow.add_node("planner",     planner_node)
        workflow.add_node("coder",       coder_node)
        workflow.add_node("tools",       tool_node)
        workflow.add_node("reviewer",    reviewer_node)
        workflow.add_node("grace_warn",  grace_warn_node)
        workflow.add_node("grace_final", grace_final_node)

        def route_after_tools_s08(state: AgentState):
            """Skip Reviewer when the tool output IS the final JSON — avoids reading 4K predictions."""
            from langchain_core.messages import ToolMessage
            messages = state.get("messages", [])
            for msg in reversed(messages):
                if isinstance(msg, ToolMessage):
                    c = msg.content or ""
                    if '"status": "complete"' in c or '"status":"complete"' in c:
                        return END  # predictions captured by framework; Reviewer has nothing to do
                    break
            if tracker.is_exhausted():
                return END
            return "reviewer"

        workflow.set_entry_point("planner")
        workflow.add_edge("planner", "coder")
        workflow.add_conditional_edges("coder", route_after_coder, {"tools": "tools", "reviewer": "reviewer", END: END})
        workflow.add_conditional_edges("tools", route_after_tools_s08, {"reviewer": "reviewer", END: END})
        workflow.add_conditional_edges("reviewer", route_after_reviewer, {"coder": "coder", "grace_warn": "grace_warn", "grace_final": "grace_final", END: END})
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
            scenario_name, model_label, "iterative_explorer",
            f"P={thinking_level_planner}, C={thinking_level_coder}, R={thinking_level_reviewer}",
            total_time, final_state, rmse_result, baseline["rmse_normalized"], result_json,
            tracker=tracker,
        )
        save_results(scenario_id, ret)
        return ret

    finally:
        close_scenario_log()


def run_scenario_09(
        baseline: dict,
        scenario_id: str = "09",
        scenario_name: str = "09 \u2014 Domain Expert Pipeline",
        max_iterations: int = 20,
        thinking_level_de: str = "high",
        thinking_level_mod: str = "high",
        model_id_de: str | None = None,
        model_id_mod: str | None = None,
) -> dict:
    resolved_de  = model_id_de  or GEMINI_MODEL_ID
    resolved_mod = model_id_mod or GEMINI_MODEL_ID

    DE_INSTRUCTIONS = """\
You are the Data Engineer in a Data Science multi-agent pipeline.
Your entire focus is on data exploration, cleaning, and feature engineering.

Rules:
- Execute python_repl tool calls to prep the data.
- Explore the data, clean it, engineer any features you judge useful, normalise, and build sliding windows.
- Save the prepped and windowed datasets in the REPL state (X_train, y_train, X_val, y_val).
- NEVER print large arrays. Print only shapes or summary statistics.
- Once X_train, y_train, X_val, y_val are ready and shaped correctly, print "DATA_ENGINEERING_COMPLETE" and stop making tool calls.
- Do NOT train models. Your job is ONLY to prep the data.
"""

    MOD_INSTRUCTIONS = """\
You are the Modeler in a Data Science multi-agent pipeline.
The Data Engineer has prepared `X_train, y_train, X_val, y_val` in the REPL namespace.

Rules:
- Your job is to test and optimize machine learning models to beat the baseline RMSE.
- Try multiple algorithms (Ridge, XGBoost, LightGBM) and tune their hyperparameters.
- Hardware Acceleration: When training models (like XGBoost, LightGBM, or RandomForest), you MUST set `n_jobs=-1` to use all available CPU cores. If the algorithm supports GPU acceleration (e.g., XGBoost `device='cuda'`), use it. Ignore any previous rules about n_jobs=1.
- Execute python_repl calls to fit models and evaluate on X_val/y_val.
- NEVER print the full `preds.tolist()` array. Store predictions in a variable and print only summary statistics (e.g. `n_predictions` and `rmse`). 
- Predictions must stay in normalized [0,1] scale. DO NOT inverse_transform.
- n_predictions in your JSON MUST equal len(X_val) = 4257.
- Once you have the best model/ensemble, generate the final JSON output.
"""

    S09_INITIAL_PROMPT = """\
The dataset is ALREADY LOADED in the REPL namespace as `df`.
Start by exploring the data, then perform cleaning, splitting, windowing, and feature engineering.
Remember to apply statistical relevance checks for any new features to ensure the model doesn't overfit on noise.
When finished, print "DATA_ENGINEERING_COMPLETE".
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

        de_node  = make_gemini_agent_node(
            role="Data Engineer", role_instructions=DE_INSTRUCTIONS, tracker=tracker, tools=all_tools,
            thinking_level=thinking_level_de, bind_tools=True,
            model_id=resolved_de,
        )
        mod_node = make_gemini_agent_node(
            role="Modeler", role_instructions=MOD_INSTRUCTIONS, tracker=tracker, tools=[python_repl],
            thinking_level=thinking_level_mod, bind_tools=True,
            model_id=resolved_mod,
        )

        grace_warn_node, grace_final_node = make_grace_nodes(AgentState)

        def route_after_de(state: AgentState):
            messages = state.get("messages", [])
            if not messages: return END
            if tracker.is_exhausted(): return END
            last = messages[-1]
            if hasattr(last, "tool_calls") and last.tool_calls:
                return "tools"
            return "de"  # DE didn't produce a tool call — loop back so it can

        def route_after_mod(state: AgentState):
            messages = state.get("messages", [])
            if not messages: return END
            if tracker.is_exhausted(): return END
            last = messages[-1]
            if hasattr(last, "tool_calls") and last.tool_calls:
                return "tools"

            it = state.get("iteration_count", 0)
            if it >= max_iterations - 1: return "grace_final"
            if it >= max_iterations - 2: return "grace_warn"

            # Detect empty-response spin: if the last 3 Modeler messages all had
            # no tool_calls and no text output, escalate to grace_warn immediately.
            empty_streak = 0
            for m in reversed(messages):
                if not isinstance(m, AIMessage): continue
                if getattr(m, "name", "") != "Modeler": break
                has_tc = bool(getattr(m, "tool_calls", None))
                has_text = bool(_normalize_content(m.content).strip())
                if not has_tc and not has_text:
                    empty_streak += 1
                else:
                    break
                if empty_streak >= 3:
                    return "grace_warn"
            return "mod"

        def route_after_tools(state: AgentState):
            from langchain_core.messages import ToolMessage
            messages = state.get("messages", [])
            step = state.get("current_step", "")
            it   = state.get("iteration_count", 0)
            last_tool_output = ""
            for msg in reversed(messages):
                if isinstance(msg, ToolMessage):
                    last_tool_output = msg.content or ""
                    if '"status": "complete"' in last_tool_output or '"status":"complete"' in last_tool_output:
                        return END
                    break
            if step == "grace_final": return END
            
            # Check if DE declared complete
            if "DATA_ENGINEERING_COMPLETE" in last_tool_output:
                return "mod"
            
            # Determine active agent
            mod_active = any(getattr(m, "name", "") == "Modeler" for m in messages if isinstance(m, AIMessage))
            
            if it >= max_iterations - 1: return "grace_final"
            if it >= max_iterations - 2: return "grace_warn"
            
            return "mod" if mod_active else "de"

        workflow = StateGraph(AgentState)
        workflow.add_node("de",          de_node)
        workflow.add_node("mod",         mod_node)
        workflow.add_node("tools",       tool_node)
        workflow.add_node("grace_warn",  grace_warn_node)
        workflow.add_node("grace_final", grace_final_node)

        workflow.set_entry_point("de")
        
        workflow.add_conditional_edges("de", route_after_de, {"tools": "tools", "de": "de", END: END})
        workflow.add_conditional_edges("mod", route_after_mod, {"tools": "tools", "grace_final": "grace_final", "grace_warn": "grace_warn", "mod": "mod", END: END})
        
        workflow.add_conditional_edges("tools", route_after_tools, {
            "de": "de", "mod": "mod", "grace_warn": "grace_warn", "grace_final": "grace_final", END: END
        })
        def route_after_grace_s09(state: AgentState):
            messages = state.get("messages", [])
            mod_active = any(
                getattr(m, "name", "") == "Modeler"
                for m in messages
                if isinstance(m, AIMessage)
            )
            return "mod" if mod_active else "de"

        workflow.add_conditional_edges("grace_warn",  route_after_grace_s09, {"mod": "mod", "de": "de"})
        workflow.add_conditional_edges("grace_final", route_after_grace_s09, {"mod": "mod", "de": "de"})
        graph = workflow.compile()

        final_state, rmse_result, result_json, total_time = run_gemini_agent(
            graph, baseline, S09_INITIAL_PROMPT, max_iterations, scenario_name
        )

        model_label = f"DE={resolved_de} / M={resolved_mod}"

        ret = build_return_dict(
            scenario_name, model_label, "domain_expert",
            f"DE={thinking_level_de}, M={thinking_level_mod}",
            total_time, final_state, rmse_result, baseline["rmse_normalized"], result_json,
            tracker=tracker,
        )
        save_results(scenario_id, ret)
        return ret

    finally:
        close_scenario_log()


def run_scenario_10(
        baseline: dict,
        scenario_id: str = "10",
        scenario_name: str = "10 \u2014 Doer + Critique (Two-Pass)",
        max_iterations: int = 25,
        thinking_level_doer: str = "low",
        thinking_level_critique: str = "high",
        model_id_doer: str | None = None,
        model_id_critique: str | None = None,
) -> dict:
    """
    Two-pass Doer + Critique architecture.

    Pass 1: Doer (Flash-high) runs the full pipeline autonomously.
    Handoff: Doer prints a pipeline summary; Critique (Flash-Lite-low) reads it
             and writes targeted feedback about what has NOT been tried.
    Pass 2: Doer receives the critique and produces an improved solution.
    Result: best RMSE of Pass 1 and Pass 2 is kept.
    """
    from src.config import GEMINI_MODEL_ID_FLASH

    resolved_doer     = model_id_doer     or GEMINI_MODEL_ID_FLASH
    resolved_critique = model_id_critique or GEMINI_MODEL_ID  # flash-lite, cheap

    DOER_INSTRUCTIONS = f"""\
You are a Data Scientist solving a time series forecasting task autonomously.

{TASK_PROMPT}

Use python_repl to execute all code. Start with EDA, then clean data, engineer features,
train and evaluate models, and output predictions in the required JSON format.
After your first complete solution you will be asked to summarise your pipeline,
then receive feedback from a Critic. Use that feedback to guide an improved second solution.
"""

    CRITIQUE_INSTRUCTIONS = """\
You are a Data Science Critic. The Doer has completed a forecasting pipeline and
printed a full summary of what was tried.

Read the summary carefully. Write ONE short paragraph (3-5 sentences) of specific,
actionable critique — suggest concrete approaches the Doer has NOT tried yet.
Focus on what is most likely to reduce RMSE further.

Rules:
- Do NOT write code. Do NOT call any tools.
- Be specific: name techniques, not vague directions.
- Do not repeat things the Doer already tried.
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

        doer_node = make_gemini_agent_node(
            role="Doer", role_instructions=DOER_INSTRUCTIONS, tracker=tracker,
            tools=all_tools, thinking_level=thinking_level_doer, bind_tools=True,
            model_id=resolved_doer,
        )
        critique_node_agent = make_gemini_agent_node(
            role="Critique", role_instructions=CRITIQUE_INSTRUCTIONS, tracker=tracker,
            tools=[], thinking_level=thinking_level_critique, bind_tools=False,
            model_id=resolved_critique,
        )

        grace_warn_node, grace_final_node = make_grace_nodes(AgentState)

        # Closure: track Pass 1 result so we can keep best-of-two
        pass_1_result: dict = {"predictions": None, "rmse": None}

        # ---------- inject nodes (pure HumanMessage injectors, no API calls) ----------

        def summarise_inject_node(state: AgentState):
            """After Pass 1 JSON captured: truncate the predictions from the ToolMessage
            (prevents 4K-float context spike in Critique and Pass 2), then ask Doer
            to print a pipeline summary."""
            import json as _json
            from langchain_core.messages import ToolMessage

            new_messages = []
            rmse_info = ""

            for tm in reversed(state.get("messages", [])):
                if not isinstance(tm, ToolMessage):
                    continue
                c = tm.content or ""
                if '"status": "complete"' not in c and '"status":"complete"' not in c:
                    break
                result = extract_result(c)
                if result and result.get("predictions"):
                    preds = result["predictions"]
                    try:
                        rr = compute_rmse_auto_scale(preds, baseline)
                        rv = rr.get("rmse_normalized")
                        if rv is not None:
                            rmse_info = f" Your normalised RMSE was {rv:.4f} (target \u2264 0.07)."
                            pass_1_result["predictions"] = preds
                            pass_1_result["rmse"] = rv
                    except Exception:
                        pass
                    # Replace the ToolMessage in state using the SAME id so
                    # add_messages reducer overwrites rather than appends.
                    stub = {k: v for k, v in result.items() if k != "predictions"}
                    stub["predictions"] = f"[{len(preds)} values \u2014 extracted by framework]"
                    new_messages.append(ToolMessage(
                        content=f"```json\n{_json.dumps(stub, indent=2)}\n```",
                        tool_call_id=tm.tool_call_id,
                        id=tm.id,          # same id → replaces original in state
                    ))
                break

            new_messages.append(HumanMessage(content=(
                f"[Summary Request] Your first solution is complete.{rmse_info}\n"
                "Before the Critic reviews your work, summarise your full pipeline "
                "in a single python_repl call \u2014 print to stdout:\n"
                "  - Data cleaning steps taken\n"
                "  - Features engineered (and why)\n"
                "  - Every model trained and its validation RMSE\n"
                "  - What you tried that did NOT help\n"
                "  - What you have NOT tried yet\n"
                "Do not train new models in this step."
            )))
            return {
                "messages": new_messages,
                "current_step": "summarising",
            }

        def critique_inject_node(state: AgentState):
            """After Critique agent runs: inject its feedback as a HumanMessage to Doer."""
            messages = state.get("messages", [])
            critique_text = ""
            for msg in reversed(messages):
                if isinstance(msg, AIMessage) and getattr(msg, "name", "") == "Critique":
                    critique_text = _normalize_content(msg.content)
                    break
            it        = state.get("iteration_count", 0)
            remaining = max(0, max_iterations - it)
            rmse_info = (
                f"{pass_1_result['rmse']:.4f}"
                if pass_1_result["rmse"] is not None
                else "see above"
            )
            msg = (
                f"[Pass 2] Critic has reviewed your pipeline.\n"
                f"Pass 1 RMSE: {rmse_info} | Baseline: {baseline['rmse_normalized']:.4f} | Target: \u2264 0.07\n\n"
                f"Critic\u2019s feedback:\n{critique_text}\n\n"
                f"You have approximately {remaining} iterations remaining. "
                "Build on your existing work and produce an improved solution. "
                "Output final predictions in the required JSON format."
            )
            return {
                "messages": [HumanMessage(content=msg)],
                "current_step": "pass_2",
            }

        # ---------- routing ----------

        def route_after_doer(state: AgentState):
            messages = state.get("messages", [])
            if not messages: return END
            last = messages[-1]
            step = state.get("current_step", "")
            it   = state.get("iteration_count", 0)

            if tracker.is_exhausted(): return END

            if step == "grace_final":
                return "tools" if (hasattr(last, "tool_calls") and last.tool_calls) else END

            if hasattr(last, "tool_calls") and last.tool_calls:
                return "tools"

            # No tool call — if in summarising phase, skip to critique directly
            if step == "summarising":
                return "critique_agent"

            if it >= max_iterations - 1: return "grace_final"
            if it >= max_iterations - 2: return "grace_warn"
            return END

        def route_after_tools(state: AgentState):
            from langchain_core.messages import ToolMessage
            messages = state.get("messages", [])
            step = state.get("current_step", "")
            it   = state.get("iteration_count", 0)

            if tracker.is_exhausted(): return END

            last_tool = ""
            for msg in reversed(messages):
                if isinstance(msg, ToolMessage):
                    last_tool = msg.content or ""
                    break

            complete = '"status": "complete"' in last_tool or '"status":"complete"' in last_tool

            if step == "grace_final":
                return END

            if step == "summarising":
                # Doer printed summary — hand off to Critique
                return "critique_agent"

            if step == "pass_2":
                if complete: return END
                if it >= max_iterations - 1: return "grace_final"
                if it >= max_iterations - 2: return "grace_warn"
                return "doer"

            # Pass 1 normal operation
            if complete:
                return "summarise_inject"

            if it >= max_iterations - 1: return "grace_final"
            if it >= max_iterations - 2: return "grace_warn"
            return "doer"

        # ---------- graph wiring ----------

        workflow = StateGraph(AgentState)
        workflow.add_node("doer",             doer_node)
        workflow.add_node("tools",            tool_node)
        workflow.add_node("summarise_inject", summarise_inject_node)
        workflow.add_node("critique_agent",   critique_node_agent)
        workflow.add_node("critique_inject",  critique_inject_node)
        workflow.add_node("grace_warn",       grace_warn_node)
        workflow.add_node("grace_final",      grace_final_node)

        workflow.set_entry_point("doer")
        workflow.add_conditional_edges(
            "doer", route_after_doer,
            {"tools": "tools", "critique_agent": "critique_agent",
             "grace_warn": "grace_warn", "grace_final": "grace_final", END: END},
        )
        workflow.add_conditional_edges(
            "tools", route_after_tools,
            {"doer": "doer", "summarise_inject": "summarise_inject",
             "critique_agent": "critique_agent",
             "grace_warn": "grace_warn", "grace_final": "grace_final", END: END},
        )
        workflow.add_edge("summarise_inject", "doer")
        workflow.add_edge("critique_agent",   "critique_inject")
        workflow.add_edge("critique_inject",  "doer")
        workflow.add_edge("grace_warn",       "doer")
        workflow.add_edge("grace_final",      "doer")
        graph = workflow.compile()

        # ---------- invoke ----------

        t0          = time.time()
        final_state = graph.invoke({
            "messages":         [HumanMessage(content=TASK_PROMPT)],
            "plan":             "",
            "current_step":     "",
            "code_output":      "",
            "errors":           "",
            "agent_memory":     "",
            "step_timings":     {},
            "step_outputs":     {},
            "predictions":      None,
            "rmse":             None,
            "tokens_used":      0,
            "tokens_remaining": GEMINI_TOKEN_BUDGET,
            "iteration_count":  0,
            "max_iterations":   max_iterations,
        })
        total_time = time.time() - t0

        # ---------- best-of-two evaluation ----------
        # Pass 1 predictions were captured in the closure before the ToolMessage
        # was truncated. Pass 2 predictions come from the message scan.
        # We skip stubs (predictions is a string placeholder, not a list of floats).

        result_json  = None
        rmse_result  = None

        def _try_register(preds, label):
            nonlocal result_json, rmse_result
            if not preds or not isinstance(preds, list):
                return
            if isinstance(preds[0], str):
                return  # stub — skip
            try:
                rr = compute_rmse_auto_scale(preds, baseline)
                if rmse_result is None or rr["rmse_normalized"] < rmse_result["rmse_normalized"]:
                    rmse_result = rr
                    result_json = {"status": "complete", "predictions": preds,
                                   "model_description": label,
                                   "n_predictions": len(preds)}
            except Exception:
                pass

        # Seed with Pass 1 (captured before truncation)
        if pass_1_result.get("predictions"):
            _try_register(pass_1_result["predictions"], "Pass 1")

        # Scan messages for Pass 2 complete JSON
        from langchain_core.messages import ToolMessage as _TM
        for msg in final_state["messages"]:
            if not isinstance(msg, _TM):
                continue
            c = msg.content or ""
            if '"status": "complete"' not in c and '"status":"complete"' not in c:
                continue
            r = extract_result(c)
            if not r:
                continue
            preds = r.get("predictions", [])
            _try_register(preds, r.get("model_description", "Pass 2"))

        from src.scenarios._common import print_scenario_summary
        print_scenario_summary(scenario_name, total_time, final_state, rmse_result, baseline["rmse_normalized"])

        model_label = resolved_doer
        if resolved_critique != resolved_doer:
            model_label = f"Doer={resolved_doer} / Critique={resolved_critique}"

        ret = build_return_dict(
            scenario_name, model_label, "doer_critique",
            f"Doer={thinking_level_doer}, Critique={thinking_level_critique}",
            total_time, final_state, rmse_result, baseline["rmse_normalized"], result_json,
            tracker=tracker,
        )
        save_results(scenario_id, ret)
        return ret

    finally:
        close_scenario_log()
