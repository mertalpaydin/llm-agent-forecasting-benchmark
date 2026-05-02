"""
Per-scenario TXT log utility.

Usage in a scenario's run_scenario():
    from src.logging_utils import open_scenario_log, close_scenario_log

    log_path = open_scenario_log(SCENARIO_ID, RESULTS_DIR)
    try:
        final_state = graph.invoke(initial_state)
    finally:
        close_scenario_log()

log_verbose(text) — writes ONLY to the log file (full content, not truncated)
log_step(text)    — writes to BOTH the log file AND stdout (notebook sees this)
relative_path(p)  — returns a repo-relative path string (privacy: no home dir)
"""
from pathlib import Path

_current_log = None   # currently open log file handle

# Lazily resolved: the repo root (parent of src/)
_ROOT: Path | None = None


def _get_root() -> Path:
    global _ROOT
    if _ROOT is None:
        # Walk up from this file's location until pyproject.toml is found
        p = Path(__file__).resolve().parent
        for _ in range(6):
            if (p / "pyproject.toml").exists():
                _ROOT = p
                return _ROOT
            p = p.parent
        _ROOT = Path(__file__).resolve().parent.parent  # fallback
    return _ROOT


def relative_path(p) -> str:
    """
    Return a short, repo-relative path string.
    Falls back to the filename only if the path is outside the repo root.
    Uses forward slashes for cross-platform readability in logs/notebooks.
    """
    p = Path(p)
    try:
        rel = p.relative_to(_get_root())
        return str(rel).replace("\\", "/")
    except ValueError:
        return p.name


# ---------------------------------------------------------------------------
# Lifecycle
# ---------------------------------------------------------------------------

def open_scenario_log(scenario_id: str, log_dir: Path) -> Path:
    """
    Open a new log file for the scenario.  Closes any previously open log.
    Returns the absolute path (use relative_path() before printing it).
    """
    global _current_log
    if _current_log is not None:
        try:
            _current_log.close()
        except Exception:
            pass

    path = Path(log_dir) / f"scenario_{scenario_id}_log.txt"
    _current_log = open(path, "w", encoding="utf-8", buffering=1)  # line-buffered
    return path


def close_scenario_log() -> None:
    """Flush and close the current log file."""
    global _current_log
    if _current_log is not None:
        try:
            _current_log.flush()
            _current_log.close()
        except Exception:
            pass
        _current_log = None


# ---------------------------------------------------------------------------
# Write helpers
# ---------------------------------------------------------------------------

def log_verbose(text: str) -> None:
    """Write to log file only — NOT shown in notebook."""
    if _current_log is not None:
        try:
            _current_log.write(text)
            if not text.endswith("\n"):
                _current_log.write("\n")
        except Exception:
            pass


def log_step(text: str) -> None:
    """Write to BOTH notebook stdout AND log file."""
    try:
        print(text)
    except UnicodeEncodeError:
        # Windows console may not support all Unicode — fall back to ASCII-safe output
        print(text.encode("ascii", errors="replace").decode("ascii"))
    if _current_log is not None:
        try:
            _current_log.write(text)
            if not text.endswith("\n"):
                _current_log.write("\n")
        except Exception:
            pass