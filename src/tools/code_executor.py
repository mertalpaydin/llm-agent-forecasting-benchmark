"""
Isolated persistent Python REPL tool for LangGraph agents.

Why not exec(globals())?
  The naive exec(code, globals()) approach pollutes the notebook's own
  namespace, creates cross-scenario state contamination, and silently
  swallows stderr. This module uses a dedicated dict (_REPL_NAMESPACE)
  that is completely isolated from the calling process's globals.

Usage
-----
from src.tools.code_executor import reset_namespace, get_executor_tool

reset_namespace()           # call once before each scenario run
python_repl = get_executor_tool()
tool_node = ToolNode([python_repl, ...])
"""
import io
import traceback
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
import pandas as pd
from langchain_core.tools import tool

from src.config import DATA_PATH, PRELOADED_LIBRARIES_MSG
from src.logging_utils import log_step, log_verbose

# ---------------------------------------------------------------------------
# Persistent execution namespace — one per scenario
# ---------------------------------------------------------------------------
_REPL_NAMESPACE: dict = {}


def reset_namespace() -> None:
    """
    Clear the REPL namespace and pre-seed it with DATA_PATH and a pre-loaded
    raw dataframe `df` so agents can start exploring immediately.
    Call this before starting every scenario run.
    """
    global _REPL_NAMESPACE
    _REPL_NAMESPACE = {
        "DATA_PATH": str(DATA_PATH),
        "df":        pd.read_csv(DATA_PATH),
        "pd":        pd,
    }


# Seed with DATA_PATH on first import
reset_namespace()


# ---------------------------------------------------------------------------
# Tool factory — returns a fresh @tool bound to the current namespace
# ---------------------------------------------------------------------------

def get_executor_tool():
    """
    Returns the python_repl LangChain tool bound to the current _REPL_NAMESPACE.
    Call reset_namespace() before each scenario, then call this to get a
    namespace-isolated tool for that run.
    """

    @tool
    def python_repl(code: str) -> str:
        """
        Execute Python code in a persistent session.
        Variables and imports survive between calls within the same scenario.

        Rules:
        - Do NOT run pip install — all required libraries are pre-installed.
        - Always use print() to see values; return values are NOT shown.
        - DATA_PATH is pre-set — use it to load the dataset.

        Returns stdout output, or an error traceback if execution fails.
        """
        stdout_buf = io.StringIO()
        stderr_buf = io.StringIO()
        try:
            with redirect_stdout(stdout_buf), redirect_stderr(stderr_buf):
                exec(code, _REPL_NAMESPACE)  # noqa: S102

            out = stdout_buf.getvalue()
            err = stderr_buf.getvalue()

            parts = []
            if out:
                parts.append(out.rstrip())
            if err:
                parts.append(f"[stderr]:\n{err.rstrip()}")

            result = "\n".join(parts) if parts else "Executed successfully (no output)."
            log_step("  -> python_repl: executed")
            log_verbose(f"[Tool output]:\n{result}\n")
            return result

        except Exception:
            error_msg = f"[ERROR]\n{traceback.format_exc()}"
            log_step("  -> python_repl: ERROR")
            log_verbose(f"[Tool output]:\n{error_msg}\n")
            return error_msg

    return python_repl


# ---------------------------------------------------------------------------
# Convenience: combined tool list for scenarios
# ---------------------------------------------------------------------------

def get_all_tools(eda_tools: list | None = None):
    """
    Returns [python_repl] + eda_tools (if provided).
    Convenience wrapper so scenarios don't have to import both modules.
    """
    executor = get_executor_tool()
    if eda_tools:
        return [executor] + list(eda_tools)
    return [executor]
