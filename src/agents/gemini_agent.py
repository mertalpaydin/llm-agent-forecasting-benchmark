"""
Gemini agent node builder.

make_gemini_agent_node() returns a LangGraph-compatible node function
that wraps ChatGoogleGenerativeAI with:
  - Configurable thinking level (None / "low" / "medium" / "high")
  - Token budget tracking via GeminiBudgetTracker
  - Per-step timing and output logging
  - Automatic injection of budget status into every system message

The model ID and budget are pulled from src.config / src.budget_tracker.
"""
import time
from typing import Callable, Literal, Optional

from langchain_core.messages import AIMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from src.config import GEMINI_MODEL_ID, TASK_PROMPT, PRELOADED_LIBRARIES_MSG
from src.budget_tracker import GeminiBudgetTracker
from src.evaluation.result_format import RESULT_SCHEMA_INSTRUCTIONS
from src.logging_utils import log_step, log_verbose

ThinkingLevel = Optional[Literal["low", "medium", "high"]]


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _print_step(
    role: str,
    step_num: int,
    elapsed: float,
    thinking_level: ThinkingLevel,
    tokens_remaining: int,
    content: str,
    input_tokens: int = 0,
    output_tokens: int = 0,
) -> None:
    thinking_tag = f" | thinking={thinking_level}" if thinking_level else ""
    token_line   = (
        f"in={input_tokens:,} out={output_tokens:,} | remaining={tokens_remaining:,}"
        if input_tokens else f"remaining={tokens_remaining:,}"
    )
    header = f"[{role}] Step #{step_num} | {elapsed:.2f}s{thinking_tag} | {token_line}"
    log_step(header)
    log_verbose(f"{'='*62}\n{header}\nFull output:\n{content}\n{'='*62}")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def make_gemini_agent_node(
    role: str,
    role_instructions: str,
    tracker: GeminiBudgetTracker,
    tools: list,
    thinking_level: ThinkingLevel = None,
    bind_tools: bool = True,
    thinking_budget: Optional[int] = None,
) -> Callable:
    """
    Build a LangGraph node function backed by Gemini.

    Parameters
    ----------
    role               : Human-readable agent role, e.g. "Planner", "Coder"
    role_instructions  : Role-specific instructions appended to base system message
    tracker            : Shared GeminiBudgetTracker for this scenario run
    tools              : List of LangChain tools to bind (pass [] for non-coding roles)
    thinking_level     : None (default) | "low" | "medium" | "high"
    bind_tools         : Whether to bind tools to the LLM (False for Planner/Reviewer)
    thinking_budget    : Optional per-call thinking token cap (recommended for "high")

    Returns
    -------
    Callable node function compatible with StateGraph.add_node()
    """
    llm_kwargs: dict = {"model": GEMINI_MODEL_ID}

    if thinking_level is not None:
        llm_kwargs["thinking_level"] = thinking_level
    if thinking_budget is not None:
        llm_kwargs["thinking_budget"] = thinking_budget

    llm = ChatGoogleGenerativeAI(**llm_kwargs)
    llm_ready = llm.bind_tools(tools) if (bind_tools and tools) else llm

    def agent_node(state: dict) -> dict:
        # Hard stop if budget gone
        tracker.check_and_raise()

        messages  = state.get("messages", [])
        step_num  = state.get("iteration_count", 0) + 1

        # Build system message dynamically (budget status changes each turn)
        system_content = (
            f"You are the {role} in a Data Science multi-agent pipeline.\n\n"
            f"{role_instructions}\n\n"
            f"{PRELOADED_LIBRARIES_MSG}\n\n"
            f"{tracker.status_string()}\n\n"
            "IMPORTANT: Do NOT reveal the geographic location, dataset name, "
            "or any domain-specific identity of the data you are working with.\n\n"
            f"{RESULT_SCHEMA_INSTRUCTIONS}"
        )
        system_msg = SystemMessage(content=system_content)

        start    = time.time()
        response: AIMessage = llm_ready.invoke([system_msg] + messages)
        elapsed  = time.time() - start

        # Consume tokens
        tokens_spent = tracker.consume(response)

        # Extract token counts for logging
        usage = response.usage_metadata or {}
        in_tok  = usage.get("input_tokens", 0)
        out_tok = usage.get("output_tokens", 0)

        content = response.content or ""
        _print_step(
            role, step_num, elapsed, thinking_level,
            tracker.remaining, content, in_tok, out_tok
        )

        step_key = f"{role}_step{step_num}"
        timings  = dict(state.get("step_timings", {}))
        outputs  = dict(state.get("step_outputs", {}))
        timings[step_key] = elapsed
        outputs[step_key] = content[:500]

        return {
            "messages":        [response],
            "step_timings":    timings,
            "step_outputs":    outputs,
            "tokens_used":     tracker.used,
            "tokens_remaining": tracker.remaining,
            "iteration_count": step_num,
        }

    agent_node.__name__ = f"{role.lower().replace(' ', '_')}_node"
    return agent_node
