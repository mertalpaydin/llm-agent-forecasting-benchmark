"""
Run scenarios 07, 01, 11, 12 in sequence and print a summary table.
Usage:  python run_scenarios.py
"""
import os, sys
from pathlib import Path
from dotenv import load_dotenv

ROOT = Path(__file__).parent.resolve()
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env", override=True)
assert os.environ.get("GOOGLE_API_KEY"), "GOOGLE_API_KEY not set"

from src.evaluation.baseline import compute_baseline
from src.config import MODEL_E2B
from src.scenarios._common import (
    run_local_scenario,
    run_single_gemini_scenario,
    run_multi_gemini_scenario,
    run_hybrid_gemini_scenario,
)

baseline = compute_baseline(verbose=True)
print(f"Baseline RMSE (normalized): {baseline['rmse_normalized']:.4f}\n")

results = {}

# ── Scenario 07 ──────────────────────────────────────────────────────────────
print("\n" + "="*70)
print("RUNNING SCENARIO 07")
print("="*70)
results["r07"] = run_single_gemini_scenario(
    baseline      = baseline,
    scenario_id   = "07",
    scenario_name = "07 — Gemini 3 Flash | Single Agent | Low Thinking",
    max_iterations= 12,
    thinking_level= "low",
)

# ── Scenario 01 ──────────────────────────────────────────────────────────────
print("\n" + "="*70)
print("RUNNING SCENARIO 01")
print("="*70)
results["r01"] = run_local_scenario(
    baseline      = baseline,
    scenario_id   = "01",
    scenario_name = "01 — Local Gemma-4-E2B (Q6_K) | Single Agent | History",
    model_path    = MODEL_E2B,
    model_label   = "Gemma-4-E2B",
    use_self_memory = False,
    max_iterations= 12,
    architecture  = "Single agent | History",
)

# ── Scenario 11 ──────────────────────────────────────────────────────────────
print("\n" + "="*70)
print("RUNNING SCENARIO 11")
print("="*70)
results["r11"] = run_multi_gemini_scenario(
    baseline               = baseline,
    scenario_id            = "11",
    scenario_name          = "11 — Gemini 3 Flash | Planner→Coder→Reviewer | P=high, C=low, R=med",
    max_iterations         = 12,
    thinking_level_planner = "high",
    thinking_level_coder   = "low",
    thinking_level_reviewer= "medium",
)

# ── Scenario 12 ──────────────────────────────────────────────────────────────
print("\n" + "="*70)
print("RUNNING SCENARIO 12")
print("="*70)
results["r12"] = run_hybrid_gemini_scenario(
    baseline               = baseline,
    scenario_id            = "12",
    scenario_name          = "12 — Hybrid | Gemini Planner + Local E2B Coder + Gemini Reviewer",
    max_iterations         = 12,
    thinking_level_planner = "high",
    thinking_level_reviewer= "medium",
)

# ── Summary ───────────────────────────────────────────────────────────────────
print("\n\n" + "="*70)
print("RESULTS SUMMARY")
print("="*70)
print(f"{'Scenario':<55} {'RMSE (norm)':>12} {'vs Baseline':>12} {'Status':>10}")
print("-"*90)
for key, r in results.items():
    if r is None:
        print(f"  {key}: NO RESULT")
        continue
    scenario  = r.get("scenario", key)[:54]
    rmse      = r.get("rmse_normalized")
    vs        = r.get("vs_baseline_pct")
    status    = r.get("status", "unknown")
    rmse_str  = f"{rmse:.4f}" if rmse is not None else "N/A"
    vs_str    = f"{vs:+.1f}%" if vs is not None else "N/A"
    print(f"  {scenario:<55} {rmse_str:>12} {vs_str:>12} {status:>10}")
print(f"\n  Baseline RMSE: {baseline['rmse_normalized']:.4f}")