"""
Standardized agent output schema and parser.

Every scenario's system message includes RESULT_SCHEMA_INSTRUCTIONS,
telling the agent to finish by outputting a JSON block in a fixed format.
extract_result() then parses that block so RMSE can be computed automatically.
"""
import json
import re
from typing import Optional

# ---------------------------------------------------------------------------
# Instructions injected into every agent's system message
# ---------------------------------------------------------------------------
RESULT_SCHEMA_INSTRUCTIONS = """
─────────────────────────────────────────────────────────────────────────────
FINAL OUTPUT FORMAT (mandatory)
─────────────────────────────────────────────────────────────────────────────
IMPORTANT: The validation set contains thousands of predictions. Output them
via python_repl (print), NOT as raw text — generating thousands of numbers
as a text response is extremely slow and wastes your token budget.

Use this code pattern for your final step:
```python
import json
# val_preds must be in normalized [0,1] scale — do NOT inverse-transform
result = {
    "status": "complete",
    "model_description": "<short description>",
    "predictions": val_preds.tolist(),
    "n_predictions": len(val_preds)
}
print("```json")
print(json.dumps(result))
print("```")
```

If you cannot produce predictions (e.g. ran out of time, critical error),
output this directly as text (it is small enough):
```json
{"status": "failed", "reason": "<brief explanation>"}
```

Do NOT output thousands of numbers as a text response. Always use python_repl
to print the final JSON. The output will be captured and parsed automatically.
─────────────────────────────────────────────────────────────────────────────
"""


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------

def extract_result(agent_output: str) -> Optional[dict]:
    """
    Scan the agent output for a valid result JSON and return it.

    Search order (most to least preferred):
      1. Last ```json ... ``` fenced block containing a "status" key
      2. Fallback: any line that is a raw JSON object containing "status"
         (covers print() output from python_repl without fences)

    Returns a dict with at minimum {"status": "complete"|"failed"}, or None
    if no valid JSON block is found.
    """
    if not agent_output:
        return None

    # ── Primary: fenced ```json``` blocks ─────────────────────────────────
    pattern = r"```json\s*([\s\S]*?)\s*```"
    matches  = re.findall(pattern, agent_output)

    for raw in reversed(matches):
        try:
            data = json.loads(raw)
            if isinstance(data, dict) and "status" in data:
                return data
        except json.JSONDecodeError:
            try:
                cleaned = raw.replace("'", '"').rstrip(",\n ")
                data = json.loads(cleaned)
                if isinstance(data, dict) and "status" in data:
                    return data
            except Exception:
                continue

    # ── Fallback: raw JSON line (e.g., from print(json.dumps(...))) ────────
    for line in reversed(agent_output.splitlines()):
        line = line.strip()
        if line.startswith("{") and '"status"' in line:
            try:
                data = json.loads(line)
                if isinstance(data, dict) and "status" in data:
                    return data
            except json.JSONDecodeError:
                continue

    return None


def format_result_summary(result: Optional[dict], scenario_name: str) -> str:
    """Human-readable one-liner for logging."""
    if result is None:
        return f"[{scenario_name}] No valid result JSON found in agent output."
    status = result.get("status", "unknown")
    if status == "complete":
        n = result.get("n_predictions", len(result.get("predictions", [])))
        model = result.get("model_description", "unknown model")
        return f"[{scenario_name}] COMPLETE — {model} — {n} predictions"
    else:
        reason = result.get("reason", "unknown reason")
        return f"[{scenario_name}] FAILED — {reason}"
