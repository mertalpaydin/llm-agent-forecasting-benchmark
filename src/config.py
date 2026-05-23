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
GEMINI_MODEL_ID       = "gemini-3.1-flash-lite-preview"   # default (cheaper, faster)
GEMINI_MODEL_ID_FLASH = "gemini-3-flash-preview"           # for planner (S10) and S09

# Per-million-token costs (input, output) in USD
MODEL_COSTS: dict[str, tuple[float, float]] = {
    "gemini-3-flash-preview":          (0.50, 3.00),
    "gemini-3.1-flash-lite-preview":   (0.25, 1.50),
}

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
GEMINI_TOKEN_BUDGET = 200_000   # total tokens allowed across a full scenario run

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
        f"         -> n_ctx   : {n_ctx}"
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
  IMPORTANT NOTE: if you want to use LightGBM, always pass n_jobs=1  
  (e.g. lgb.LGBMRegressor(n_jobs=1)) to avoid a psutil.Process AttributeError 
  in the execution environment.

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

Your task — follow these steps EXACTLY as written. Do NOT deviate.

STEP 1 — Explore the data:
  check data shape, data types and check for missing values

STEP 2 — Clean (follow this exact order):
  # a) Drop the row-index column if present
  if "No" in df.columns:
      df.drop("No", axis=1, inplace=True)
  # b) Encode categorical columns as integers
  for col in df.select_dtypes(include="object").columns:
      df[col] = df[col].astype("category").cat.codes
  # c) Forward-fill the target, then drop remaining NaN rows
  df["pm2.5"] = df["pm2.5"].ffill()
  df.dropna(inplace=True)
  df_clean = df.copy()
  print("df_clean shape:", df_clean.shape)  # expected: ~43800 rows

STEP 3 — Temporal row split (use this formula exactly):
  n       = len(df_clean)
  n_test  = int(n * 0.1)
  n_valid = int(n * 0.1)
  n_train = n - n_valid - n_test
  train_rows = df_clean.iloc[:n_train]
  val_rows   = df_clean.iloc[n_train : n_train + n_valid]
  test_rows  = df_clean.iloc[n_train + n_valid:]
  print(len(train_rows), len(val_rows), len(test_rows))
  # Expected: 35040 train, 4380 val, 4380 test

STEP 4 — Normalize (fit on train only):
  from sklearn.preprocessing import MinMaxScaler
  scaler = MinMaxScaler()
  train_arr = scaler.fit_transform(train_rows)
  val_arr   = scaler.transform(val_rows)

STEP 5 — Build sliding windows PER SPLIT (DO NOT window the full dataset):
  WINDOW = 100; GAP = 23
  target_col = list(df_clean.columns).index("pm2.5")
  X_train, y_train = [], []
  for i in range(len(train_arr) - WINDOW - GAP):
      X_train.append(train_arr[i:i+WINDOW].flatten())
      y_train.append(train_arr[i+WINDOW+GAP, target_col])
  X_val, y_val = [], []
  for i in range(len(val_arr) - WINDOW - GAP):
      X_val.append(val_arr[i:i+WINDOW].flatten())
      y_val.append(val_arr[i+WINDOW+GAP, target_col])
  X_train = np.array(X_train); y_train = np.array(y_train)
  X_val   = np.array(X_val);   y_val   = np.array(y_val)
  print("X_train:", X_train.shape, "X_val:", X_val.shape)
  # Expected: X_val shape (4257, ...)

STEP 6 — Train a regression model:
  Fit on (X_train, y_train). Evaluate on (X_val, y_val).
  import numpy as np
  from sklearn.metrics import mean_squared_error
  rmse = np.sqrt(mean_squared_error(y_val, preds))   # NOTE: do NOT use squared=False (unsupported)
  print("Val RMSE (normalized):", rmse)
  print("n_predictions:", len(preds))
  # Baseline DummyRegressor achieves 0.0987 — your model MUST beat this.
  # Target: RMSE <= 0.07

STEP 7 — Output predictions in normalized [0,1] scale.
  DO NOT inverse_transform. Predictions must stay in the normalized scale.

CRITICAL RULES:
- Step 2 dropna is mandatory — removes leading rows that ffill cannot fill (~24 rows).
  Skipping causes a row-count mismatch with the evaluation baseline.
- Use the exact split formula in Step 3 — yields 35040/4380/4380.
- Build windows on each split SEPARATELY (train_arr and val_arr independently).
  NEVER window the full dataset then split by index.
- n_predictions in your JSON MUST equal len(X_val) = 4257.

Proceed step by step — one code block per turn. Read each output before the next step.
This is a multi-step agentic process. Carry forward all variables between turns.

Your final output MUST be a JSON code block in exactly this format:
```json
{
  "status": "complete",
  "model_description": "XGBoost with 100-hour sliding window",
  "predictions": [0.12, 0.14, 0.09],
  "n_predictions": 4257
}
```
"""
