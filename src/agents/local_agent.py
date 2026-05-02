"""
Local LLM agent node builder (llama-cpp / GGUF models).

make_local_agent_node() returns a LangGraph-compatible node function
and the computed n_ctx value (for logging/system message injection).

Two memory modes:
  use_self_memory=False  — standard conversation history (Scenarios 1, 2, 11, 12)
  use_self_memory=True   — self-managed <memory> block; no history (Scenarios 3, 4)

  Gemma-4 chat models require the role-based message format to generate responses correctly.
"""
import io
import os
import re
import sys
import time
from pathlib import Path
from typing import Callable

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from src.config import compute_context_limit, PRELOADED_LIBRARIES_MSG, TASK_PROMPT
from src.evaluation.result_format import RESULT_SCHEMA_INSTRUCTIONS
from src.logging_utils import log_step, log_verbose, relative_path
from src.scenarios._common import GRACE_FINAL_PROMPT

# Dynamic caps for self-memory mode are computed per-model inside
# make_local_agent_node() proportional to n_ctx — see that function.


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _build_system_message(model_label: str, n_ctx: int, use_self_memory: bool) -> str:
    ctx_warning = ""
    if n_ctx < 4000:
        ctx_warning = (
            f"\n[WARNING] Your context window is very tight (~{n_ctx} tokens). "
            "Be EXTREMELY concise. Write short, self-contained code blocks. "
            "Avoid lengthy explanations.\n"
        )

    base = f"""You are a Data Scientist assistant ({model_label}).
{TASK_PROMPT}

You have access to a Python code execution tool.
{PRELOADED_LIBRARIES_MSG}

Your context window is limited to approximately {n_ctx} tokens — be concise.
{ctx_warning}
To execute code, wrap it in a Python markdown block:
```python
# your code here
```
Only one code block per response. Print all values you want to see.
"""

    if use_self_memory:
        base += """
---------------------------------------------------------
MEMORY MANAGEMENT
---------------------------------------------------------
You have NO access to conversation history. Instead, at the END of every
response you MUST output a memory block:

<memory>
[Concise bullet-point summary of:
 - What you know about the data (columns, dtypes, missing values, etc.)
 - Steps completed so far and their results
 - Current state of the code (what variables exist)
 - Next step to execute]
</memory>

Only the content of this block will be available to you next turn.
Keep it under 400 words. Be precise — it is your only persistent memory.
---------------------------------------------------------
"""

    base += RESULT_SCHEMA_INSTRUCTIONS
    return base


def _to_chat_messages(messages: list, system_msg: str) -> list:
    """
    Convert a LangGraph message list to OpenAI-style chat format for llama.cpp.

      HumanMessage  → {"role": "user",      "content": ...}
      AIMessage     → {"role": "assistant",  "content": ...}
      ToolMessage   → {"role": "user",       "content": "[Tool output]:\\n" + content}
    """
    chat: list[dict] = [{"role": "system", "content": system_msg}]
    for msg in messages:
        if isinstance(msg, HumanMessage):
            chat.append({"role": "user", "content": msg.content or ""})
        elif isinstance(msg, AIMessage):
            chat.append({"role": "assistant", "content": msg.content or ""})
        elif isinstance(msg, ToolMessage):
            chat.append({"role": "user", "content": f"[Tool output]:\n{msg.content or ''}"})
    return chat


def _trim_chat_messages(chat_messages: list, n_ctx: int) -> list:
    """
    Heuristic context guard: if estimated prompt exceeds 80% of n_ctx,
    drop middle messages keeping system + first user + recent tail.
    Uses 4 chars ≈ 1 token as a rough estimate.

    What is always preserved (untouchable):
      index 0 — system message (full task description, schema, context warnings)
      index 1 — first user message (initial trigger, e.g. "run df.shape …")
      recent tail — the newest messages that fit the remaining budget, added
                    newest-first; this includes the agent's last response and
                    the most recent tool output.

    What can be dropped:
      Middle messages (older code attempts and their outputs), oldest first.
      After aggressive trimming the model loses history of prior failed
      approaches but always retains the task specification and its last
      exchange with the tool.
    """
    chars_budget = int(n_ctx * 0.80) * 4
    if sum(len(str(m["content"])) for m in chat_messages) <= chars_budget:
        return chat_messages

    system_and_first = chat_messages[:2]
    rest             = chat_messages[2:]
    base_chars       = sum(len(str(m["content"])) for m in system_and_first)
    remaining        = chars_budget - base_chars

    kept, running = [], 0
    for msg in reversed(rest):
        msg_len = len(str(msg["content"]))
        if running + msg_len <= remaining:
            kept.insert(0, msg)
            running += msg_len
        # Do NOT break — continue scanning older messages that may be small enough to fit

    n_dropped = len(rest) - len(kept)
    if n_dropped:
        log_step(f"  [context trim] Dropped {n_dropped} old message(s) to fit n_ctx={n_ctx}")

    return system_and_first + kept


def _parse_tool_call(content: str) -> AIMessage:
    """
    Extract the first Python code block from model output.

    Fallback chain:
      1. ```python\\n...\\n```  (standard, closed)
      2. ```\\n...\\n```        (no language tag, closed)
      3. Any triple-backtick block
      4. ```python\\n...$       (unclosed — truncated output)
      5. Entire response if it starts with Python keywords
    """
    closed_patterns = [
        r"```python\n(.*?)\n```",
        r"```\n(.*?)\n```",
        r"```(.*?)```",
    ]
    for pattern in closed_patterns:
        for code in re.findall(pattern, content, re.DOTALL):
            code = code.strip()
            if code:
                return AIMessage(content=content, tool_calls=[{
                    "name": "python_repl",
                    "args": {"code": code},
                    "id":   f"call_{os.urandom(4).hex()}",
                }])

    # Unclosed code block (output truncated mid-generation)
    for pattern in [r"```python\n(.*?)$", r"```\n(.*?)$"]:
        m = re.search(pattern, content, re.DOTALL)
        if m:
            code = m.group(1).strip()
            if code:
                return AIMessage(content=content, tool_calls=[{
                    "name": "python_repl",
                    "args": {"code": code},
                    "id":   f"call_{os.urandom(4).hex()}",
                }])

    # Final fallback: treat entire output as code if it looks like Python
    stripped = content.strip()
    if any(stripped.startswith(s) for s in ("import ", "from ", "df ", "pd.", "np.", "print(", "#", "plt.")):
        return AIMessage(content=content, tool_calls=[{
            "name": "python_repl",
            "args": {"code": stripped},
            "id":   f"call_{os.urandom(4).hex()}",
        }])

    return AIMessage(content=content)


def _extract_memory(content: str) -> str:
    """Pull the <memory>...</memory> block out of a response."""
    match = re.search(r"<memory>(.*?)</memory>", content, re.DOTALL)
    return match.group(1).strip() if match else ""


def _get_last_tool_output(messages: list) -> str:
    """Find the most recent ToolMessage in a message list."""
    for msg in reversed(messages):
        if isinstance(msg, ToolMessage):
            return msg.content or ""
    return ""


def _get_new_user_content(messages: list) -> str:
    """Return the content of the last HumanMessage or ToolMessage (the newest user turn)."""
    for msg in reversed(messages):
        if isinstance(msg, (HumanMessage, ToolMessage)):
            prefix = "[Tool output] " if isinstance(msg, ToolMessage) else ""
            return prefix + (msg.content or "")
    return ""


def _log_step_dialogue(
    model_label: str,
    step_num: int,
    elapsed: float,
    new_user_msg: str,
    content: str,
    prompt_tokens: int,
    gen_tokens: int,
    n_ctx: int,
) -> None:
    """
    Notebook output: concise one-liner with token usage.
    Log file: dialogue-style (USER / ASSISTANT) — no repeated system message.
    """
    remaining = n_ctx - prompt_tokens
    header = (
        f"[{model_label}] Step #{step_num} | "
        f"prompt={prompt_tokens} tok | gen={gen_tokens} tok | "
        f"remaining={remaining} | {elapsed:.2f}s"
    )
    log_step(header)
    log_verbose(
        f"\n{'─' * 20} [{model_label}] Step #{step_num} {'─' * 20}\n"
        f"CONTEXT:\n{new_user_msg}\n\n"
        f"[{model_label}]:\n{content}\n"
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def make_local_agent_node(
    model_path: str | Path,
    model_label: str,
    use_self_memory: bool = False,
) -> tuple[Callable, int]:
    """
    Build a LangGraph node function for a local GGUF model.

    Parameters
    ----------
    model_path      : Path to the .gguf file
    model_label     : Human-readable name for logging, e.g. "Gemma-4-E2B"
    use_self_memory : If True, use <memory> block instead of conversation history

    Returns
    -------
    (agent_node_fn, n_ctx)
    """
    model_path = Path(model_path)
    n_ctx      = compute_context_limit(model_path)
    system_msg = _build_system_message(model_label, n_ctx, use_self_memory)

    log_step(f"[{model_label}] Loading model ({relative_path(model_path)}) with n_ctx={n_ctx} …")
    try:
        from llama_cpp import Llama

        # Capture llama.cpp's stderr init warnings — send them to log file, not notebook
        _stderr_buf = io.StringIO()
        _old_stderr = sys.stderr
        sys.stderr  = _stderr_buf
        try:
            llm = Llama(
                model_path=str(model_path),
                n_ctx=n_ctx,
                n_gpu_layers=-1,    # full GPU offload
                flash_attn=True,    # eliminates V-padding warning; faster KV ops
                verbose=False,
            )
        finally:
            sys.stderr = _old_stderr
            captured = _stderr_buf.getvalue()
            if captured.strip():
                log_verbose(f"[llama.cpp init ({model_label})]:\n{captured}")

    except Exception as e:
        raise RuntimeError(f"Failed to load {model_path.name}: {e}") from e

    log_step(f"[{model_label}] Model loaded.")

    # Log system message once to the file — not repeated per step
    log_verbose(
        f"\n{'=' * 62}\n[{model_label}] SYSTEM MESSAGE\n{'=' * 62}\n"
        f"{system_msg}\n{'=' * 62}\n"
    )

    stop_tokens = ["<|end|>", "<end_of_turn>", "</s>", "<eos>"]

    # Dynamic self-memory caps — scale with the model's actual context window.
    # Using fixed global constants would over-truncate for large-context models
    # (e.g. 16K ctx) and under-protect small ones.
    #   30% of n_ctx → memory block   (~4,800 chars for 4K ctx, ~19K for 16K)
    #   25% of n_ctx → tool output    (~4,000 chars for 4K ctx, ~16K for 16K)
    _mem_chars_max      = int(n_ctx * 0.30) * 4
    _tool_out_chars_max = int(n_ctx * 0.25) * 4

    def agent_node(state: dict) -> dict:
        start    = time.time()
        messages = state.get("messages", [])
        step_num = state.get("iteration_count", 0) + 1

        # ── Build chat messages ───────────────────────────────────────────
        if use_self_memory:
            memory      = (state.get("agent_memory") or "No memory yet. This is your first turn.")
            tool_output = _get_last_tool_output(messages)

            # Cap inputs to prevent self-memory context overflow
            if len(memory) > _mem_chars_max:
                log_step(f"  [self-memory] Memory truncated {len(memory)} -> {_mem_chars_max} chars")
                memory = memory[:_mem_chars_max]
            if len(tool_output) > _tool_out_chars_max:
                log_step(f"  [self-memory] Tool output truncated {len(tool_output)} -> {_tool_out_chars_max} chars")
                tool_output = tool_output[:_tool_out_chars_max]

            tool_section  = f"\n\n[LAST TOOL OUTPUT]\n{tool_output}" if tool_output else ""
            user_content  = f"[YOUR MEMORY]\n{memory}{tool_section}"
            new_user_text = user_content
            chat_messages = [
                {"role": "system", "content": system_msg},
                {"role": "user",   "content": user_content},
            ]
        else:
            chat_messages = _to_chat_messages(messages, system_msg)
            chat_messages = _trim_chat_messages(chat_messages, n_ctx)
            new_user_text = _get_new_user_content(messages)

        # ── Inference ─────────────────────────────────────────────────────
        max_gen_tokens = min(4096, max(1024, n_ctx // 2))
        try:
            response = llm.create_chat_completion(
                messages=chat_messages,
                max_tokens=max_gen_tokens,
                stop=stop_tokens,
            )
            content       = response["choices"][0]["message"]["content"].strip()
            usage         = response.get("usage", {})
            prompt_tokens = usage.get("prompt_tokens", 0)
            gen_tokens    = usage.get("completion_tokens", 0)

        except ValueError as exc:
            if "exceed context window" in str(exc):
                log_step(f"  [{model_label}] Context overflow — forcing JSON output")
                fallback = [
                    {"role": "system", "content": system_msg},
                    {"role": "user",   "content": GRACE_FINAL_PROMPT},
                ]
                try:
                    response      = llm.create_chat_completion(
                        messages=fallback, max_tokens=512, stop=stop_tokens,
                    )
                    content       = response["choices"][0]["message"]["content"].strip()
                    usage         = response.get("usage", {})
                    prompt_tokens = usage.get("prompt_tokens", 0)
                    gen_tokens    = usage.get("completion_tokens", 0)
                except Exception as exc2:
                    log_step(f"  [{model_label}] Fallback also failed: {exc2}")
                    content       = '{"status": "failed", "reason": "context window exceeded"}'
                    prompt_tokens = gen_tokens = 0
            else:
                raise

        elapsed = time.time() - start
        _log_step_dialogue(model_label, step_num, elapsed, new_user_text,
                           content, prompt_tokens, gen_tokens, n_ctx)

        # ── Parse output ──────────────────────────────────────────────────
        ai_msg = _parse_tool_call(content)
        if ai_msg.tool_calls:
            for tc in ai_msg.tool_calls:
                log_step(f"  -> tool call: {tc['name']}")

        # ── Update observability ──────────────────────────────────────────
        step_key          = f"{model_label}_step{step_num}"
        timings           = dict(state.get("step_timings", {}))
        outputs           = dict(state.get("step_outputs", {}))
        timings[step_key] = elapsed
        outputs[step_key] = content

        updates: dict = {
            "messages":        [ai_msg],
            "step_timings":    timings,
            "step_outputs":    outputs,
            "iteration_count": step_num,
        }

        if use_self_memory:
            new_memory = _extract_memory(content)
            if new_memory:
                updates["agent_memory"] = new_memory

        return updates

    return agent_node, n_ctx