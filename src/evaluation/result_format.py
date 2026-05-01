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
When you have finished modelling and have validation-set predictions, output
your final answer as the LAST thing you write, in EXACTLY this format:

```json
{
  "status": "complete",
  "model_description": "<short description of your approach, e.g. XGBoost with 100-hour window>",
  "predictions": [<list of float predictions for the VALIDATION set>],
  "n_predictions": <integer — number of predictions>,
  "notes": "<any caveats, e.g. only partial predictions, model not converged>"
}
```

If you cannot produce predictions (e.g. ran out of time, critical error):
```json
{"status": "failed", "reason": "<brief explanation>"}
```

Do NOT wrap the JSON in any other structure. This block will be parsed
automatically to compute your RMSE score.
─────────────────────────────────────────────────────────────────────────────
"""


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------

def extract_result(agent_output: str) -> Optional[dict]:
    """
    Scan backward through all ```json blocks in the agent's output and
    return the last one that contains a "status" key.

    Returns a dict with at minimum {"status": "complete"|"failed"}, or None
    if no valid JSON block is found.
    """
    if not agent_output:
        return None

    pattern = r"```json\s*([\s\S]*?)\s*```"
    matches  = re.findall(pattern, agent_output)

    for raw in reversed(matches):
        try:
            data = json.loads(raw)
            if isinstance(data, dict) and "status" in data:
                return data
        except json.JSONDecodeError:
            # Try to recover from common issues: trailing comma, single quotes
            try:
                cleaned = raw.replace("'", '"').rstrip(",\n ")
                data = json.loads(cleaned)
                if isinstance(data, dict) and "status" in data:
                    return data
            except Exception:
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
