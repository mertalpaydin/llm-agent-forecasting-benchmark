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

ThinkingLevel = Optional[Literal["minimal", "low", "medium", "high"]]


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _normalize_content(c) -> str:
    """Coerce AIMessage.content (str or list of content parts) to a plain string."""
    if isinstance(c, list):
        return " ".join(
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in c
        )
    return c or ""


def _last_user_text(messages: list) -> str:
    """
    Return the most relevant context message for logging (most recent message
    in the conversation, regardless of type).

    Priority: ToolMessage > HumanMessage > AIMessage (for Coder context)
    Returns a labelled string so the log makes clear who sent it.
    """
    from langchain_core.messages import HumanMessage, ToolMessage, AIMessage
    if not messages:
        return ""
    last = messages[-1]
    if isinstance(last, ToolMessage):
        return f"[Tool output]\n{last.content or ''}"
    if isinstance(last, HumanMessage):
        return last.content or ""
    if isinstance(last, AIMessage):
        content = _normalize_content(last.content)
        return f"[Prior agent message]\n{content}"
    return str(getattr(last, "content", "") or "")


def _print_step(
    role: str,
    step_num: int,
    elapsed: float,
    thinking_level: ThinkingLevel,
    tokens_remaining: int,
    content: str,
    new_user_msg: str = "",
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
    log_verbose(
        f"\n{'─' * 20} [{role}] Step #{step_num} {'─' * 20}\n"
        f"CONTEXT:\n{new_user_msg}\n\n"
        f"[{role}]:\n{content}\n"
    )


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
    model_id: str | None = None,
) -> Callable:
    """
    Build a LangGraph node function backed by Gemini.

    Parameters
    ----------
    role               : Human-readable agent role, e.g. "Planner", "Coder"
    role_instructions  : Role-specific instructions appended to base system message
    tracker            : Shared GeminiBudgetTracker for this scenario run
    tools              : List of LangChain tools to bind (pass [] for non-coding roles)
    thinking_level     : None (default) | "minimal" | "low" | "medium" | "high"
    bind_tools         : Whether to bind tools to the LLM (False for Planner/Reviewer)
    model_id           : Gemini model ID to use; defaults to GEMINI_MODEL_ID from config

    Returns
    -------
    Callable node function compatible with StateGraph.add_node()
    """
    resolved_model_id = model_id or GEMINI_MODEL_ID
    llm_kwargs: dict = {"model": resolved_model_id}

    if thinking_level is not None:
        llm_kwargs["thinking_level"] = thinking_level

    llm = ChatGoogleGenerativeAI(**llm_kwargs)
    llm_ready = llm.bind_tools(tools) if (bind_tools and tools) else llm

    def agent_node(state: dict) -> dict:
        # Hard stop if budget gone
        tracker.check_and_raise()

        messages  = state.get("messages", [])
        step_num  = state.get("iteration_count", 0) + 1

        # Build system message dynamically (budget status changes each turn)
        # Only include RESULT_SCHEMA_INSTRUCTIONS for the Coder (bind_tools=True)
        # — including it for Planner/Reviewer causes them to generate tool_calls
        schema_section = f"\n{RESULT_SCHEMA_INSTRUCTIONS}" if bind_tools else ""
        system_content = (
            f"You are the {role} in a Data Science multi-agent pipeline.\n\n"
            f"{role_instructions}\n\n"
            f"{PRELOADED_LIBRARIES_MSG}\n\n"
            f"{tracker.status_string()}\n\n"
            "IMPORTANT: Do NOT reveal the geographic location, dataset name, "
            f"or any domain-specific identity of the data you are working with."
            f"{schema_section}"
        )
        system_msg = SystemMessage(content=system_content)

        start    = time.time()
        response: AIMessage = llm_ready.invoke([system_msg] + messages)
        elapsed  = time.time() - start

        # Consume tokens (track per-model for cost reporting)
        tokens_spent = tracker.consume(response, model_id=resolved_model_id)

        # Extract token counts for logging
        usage = response.usage_metadata or {}
        in_tok  = usage.get("input_tokens", 0)
        out_tok = usage.get("output_tokens", 0)

        # CRITICAL: Planner/Reviewer must NOT have tool_calls in their AIMessage.
        # If the model generates tool_calls despite bind_tools=False (by mimicking
        # conversation history), it corrupts the message chain — the next Coder call
        # sees an unanswered tool_call and produces 0 output tokens.  Strip them.
        if not bind_tools:
            tool_calls_raw = getattr(response, "tool_calls", None) or []
            if tool_calls_raw:
                log_step(
                    f"  [WARNING] {role} generated {len(tool_calls_raw)} tool_call(s) "
                    f"despite bind_tools=False — stripping to prevent history corruption."
                )
                from langchain_core.messages import AIMessage as _AIMsg
                response = _AIMsg(
                    content=response.content,
                    usage_metadata=response.usage_metadata,
                )

        content      = _normalize_content(response.content)
        new_user_msg = _last_user_text(messages)

        # When the model emits only a tool call (no text), show the submitted
        # code so the log is readable instead of a blank ASSISTANT section.
        tool_calls = getattr(response, "tool_calls", None) or []
        if not content and tool_calls:
            content = "\n".join(
                f"[calling {tc.get('name')}]\n```python\n{tc.get('args', {}).get('code', tc.get('args', {}))}\n```"
                for tc in tool_calls
            )

        _print_step(
            role, step_num, elapsed, thinking_level,
            tracker.remaining, content, new_user_msg, in_tok, out_tok
        )

        # Always log the code the Coder submitted, even when there is also text content
        if role == "Coder" and tool_calls:
            for tc in tool_calls:
                code = tc.get("args", {}).get("code", "")
                if code:
                    log_verbose(f"  [Coder code submitted]:\n```python\n{code}\n```\n")

        # Log tool calls the same way as local agent
        if tool_calls:
            for tc in tool_calls:
                log_step(f"  -> tool call: {tc.get('name', tc)}")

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
