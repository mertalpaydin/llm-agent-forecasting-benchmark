"""
Central configuration: paths, constants, and VRAM-based context window calculation.
Import from here rather than hardcoding values in scenario files.
"""
import os
import subprocess
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT      = Path(__file__).parent.parent
DATA_PATH = ROOT / "data" / "pollution.csv"
MODEL_E2B = ROOT / "models" / "gemma-4-E2B-it-UD-Q6_K_XL.gguf"
MODEL_E4B = ROOT / "models" / "gemma-4-E4B-it-UD-Q4_K_XL.gguf"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# Model IDs
# ---------------------------------------------------------------------------
GEMINI_MODEL_ID = "gemini-3-flash-preview"

# ---------------------------------------------------------------------------
# Evaluation constants  (mirror reference notebook exactly)
# ---------------------------------------------------------------------------
TIME_WINDOW       = 100   # hours of lookback for sliding window
FORECAST_DISTANCE = 24    # hours ahead to predict
VALID_TEST_SIZE   = 0.1   # fraction for each of validation and test splits
RANDOM_STATE      = 452543634

# ---------------------------------------------------------------------------
# Gemini budget
# ---------------------------------------------------------------------------
GEMINI_TOKEN_BUDGET = 500_000   # total tokens allowed across a full scenario run

# ---------------------------------------------------------------------------
# VRAM constants
# ---------------------------------------------------------------------------
# nvidia-smi --query-gpu=memory.free already reports truly free VRAM after the
# OS/driver/loader overhead has been subtracted by the GPU scheduler.
# We do NOT subtract a large overhead again
# Instead we keep only a small safety buffer so there is headroom for
# llama.cpp's own allocations (tokenizer, sampling buffers, etc.).
VRAM_SAFETY_BYTES = 300 * 1024 * 1024  # 300 MB safety margin only
KV_DTYPE_BYTES    = 2                   # float16 for KV cache
MAX_CONTEXT_CAP   = 16_384              # hard ceiling — never exceed this

# ---------------------------------------------------------------------------
# Hardcoded Gemma-4 architecture constants (keyed by model filename stem).
# Used as the primary source because llama_cpp low-level C bindings for
# n_ctx_train / n_head_kv are unreliable across versions and return 0 on
# some builds, which causes compute_context_limit() to produce n_ctx=512.
#
# Values sourced from the Gemma 4 model card / architecture inspection:
#   E2B (2B active params, MoE):  26 layers, 4 KV heads, head_dim=256
#   E4B (4B active params, MoE):  35 layers, 8 KV heads, head_dim=256
# ---------------------------------------------------------------------------
_MODEL_ARCH: dict[str, dict] = {
    "gemma-4-E2B-it-UD-Q6_K_XL": {
        "n_layers": 26, "n_kv_heads": 4, "head_dim": 256,
    },
    "gemma-4-E4B-it-UD-Q4_K_XL": {
        "n_layers": 35, "n_kv_heads": 8, "head_dim": 256,
    },
}


def get_available_vram_bytes() -> int:
    """
    Query free VRAM via nvidia-smi.
    Returns bytes, or 0 if nvidia-smi is unavailable.
    """
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        )
        if result.returncode == 0:
            free_mib = int(result.stdout.strip().split("\n")[0].strip())
            return free_mib * 1024 * 1024
    except Exception:
        pass
    return 0


def get_total_vram_bytes() -> int:
    """Query total GPU VRAM via nvidia-smi."""
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        )
        if result.returncode == 0:
            total_mib = int(result.stdout.strip().split("\n")[0].strip())
            return total_mib * 1024 * 1024
    except Exception:
        pass
    return 0


def compute_context_limit(model_path: str | Path) -> int:
    """
    Calculate the maximum safe n_ctx for a GGUF model so that
    model weights + KV cache fit within available GPU VRAM.

    Strategy (robust version — avoids fragile low-level C bindings):
    ----------------------------------------------------------------
    1. Look up architecture (n_layers, n_kv_heads, head_dim) from the
       hardcoded _MODEL_ARCH table keyed by model filename stem.
    2. Query free VRAM via nvidia-smi.
    3. Estimate weight VRAM = model file size (true for full GPU offload).
    4. KV cache per token = 2 * n_layers * n_kv_heads * head_dim * 2 bytes
    5. available = free_vram - file_size - VRAM_OVERHEAD_BYTES
    6. n_ctx = min(available // kv_per_token, MAX_CONTEXT_CAP)

    The result is passed as n_ctx= when constructing Llama(...).
    Also printed with a breakdown for transparency.
    """
    model_path = Path(model_path)
    stem       = model_path.stem  # e.g. "gemma-4-E2B-it-UD-Q6_K_XL"

    arch = _MODEL_ARCH.get(stem)
    if arch is None:
        # Unknown model — use conservative fallback
        print(f"[config] Unknown model '{stem}' — using fallback n_ctx=2048")
        return 2048

    n_layers   = arch["n_layers"]
    n_kv_heads = arch["n_kv_heads"]
    head_dim   = arch["head_dim"]

    kv_per_token = 2 * n_layers * n_kv_heads * head_dim * KV_DTYPE_BYTES  # bytes

    free_vram  = get_available_vram_bytes()
    file_size  = model_path.stat().st_size if model_path.exists() else 0
    available  = free_vram - file_size - VRAM_SAFETY_BYTES

    if free_vram == 0:
        print(f"[config] nvidia-smi unavailable — using fallback n_ctx=2048")
        return 2048

    if available <= 0:
        print(
            f"[config] WARNING: Barely enough VRAM for {model_path.name} weights alone.\n"
            f"         free={free_vram/1024**3:.2f} GB  weights={file_size/1024**3:.2f} GB\n"
            f"         Using minimal context 1024 — expect degraded performance."
        )
        return 1024

    n_ctx = int(available // kv_per_token)
    n_ctx = min(n_ctx, MAX_CONTEXT_CAP)
    n_ctx = max(n_ctx, 1024)   # floor at 1024 — below this the model is unusable

    print(
        f"[config] {model_path.name}\n"
        f"         free VRAM : {free_vram/1024**3:.2f} GB\n"
        f"         weights   : {file_size/1024**3:.2f} GB\n"
        f"         safety buf: {VRAM_SAFETY_BYTES/1024**2:.0f} MB\n"
        f"         available : {available/1024**2:.0f} MB\n"
        f"         kv/token  : {kv_per_token/1024:.1f} KB  "
        f"({n_layers} layers × {n_kv_heads} KV heads × {head_dim} head_dim × 2 × fp16)\n"
        f"         → n_ctx   : {n_ctx}"
    )
    return n_ctx


# ---------------------------------------------------------------------------
# Pre-installed library announcement for system messages
# ---------------------------------------------------------------------------
PRELOADED_LIBRARIES_MSG = """\
The following libraries are pre-installed — do NOT run pip install:
  pandas, numpy, matplotlib, scikit-learn (sklearn), statsmodels, scipy,
  xgboost, lightgbm, autogluon (autogluon.timeseries), seglearn,
  math, json, re, os, pathlib, datetime

The dataset is ALREADY LOADED. These variables exist in your namespace:
  df        — pandas DataFrame containing the raw dataset (use this directly)
  DATA_PATH — string path to the CSV file (only needed if you must reload)

You do not need to call pd.read_csv() — the data is already in `df`.
You are advised to start your task with exploring the data.
"""

# ---------------------------------------------------------------------------
# Task prompt injected into every agent (no dataset identity revealed)
# ---------------------------------------------------------------------------
TASK_PROMPT = """\
You are given access to a time series dataset containing hourly \
environmental and meteorological measurements.

Your task:
1. Explore the data, run print(df.shape) and print(df.dtypes) first
2. Clean the data, fill NaN values, encode any categorical columns
3. Engineer temporal features if useful; normalize numeric columns
4. Split temporally — train 80%, validation 10%, test 10% (no shuffling)
5. Train a regression model to predict the numeric target column 24 hours ahead
   using a 100-hour sliding lookback window.
   Window rule: for window [i : i+100], the target is the value at row i+100+24.
   Build sequences: for i in range(len(data) - 100 - 24): X.append(data[i:i+100]); y.append(data[i+100+24])
6. Output your validation-set predictions in the JSON format shown below

Do NOT ask what this dataset is. Work entirely from what you observe.
Proceed step by step — one code block per turn, read the output before writing the next.

Your final output MUST be a JSON code block in exactly this format:
```json
{
  "status": "complete",
  "model_description": "XGBoost with 100-hour sliding window",
  "predictions": [12.5, 14.2, 9.8],
  "n_predictions": 4257
}
```
"""
