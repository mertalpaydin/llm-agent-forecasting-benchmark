"""
Compute a DummyRegressor RMSE baseline that matches the reference notebook pipeline.

This gives every scenario a fair comparison point: if an agent's RMSE is lower
than the DummyRegressor baseline, it has learned something useful.

Pipeline (mirrors reference notebook exactly):
  1. Load data/pollution.csv
  2. Drop 'No' index column, build datetime index, add dayofweek
  3. Forward-fill NaN PM2.5 values, drop remaining NaN rows
  4. Temporal 80/10/10 split (no shuffle)
  5. Fit MinMaxScaler per column on train only, transform train + valid
  6. Cyclic encoding: month, day, hour, dayofweek (sin/cos pairs), cbwd (ordinal sin/cos)
  7. SegmentXYForecast(width=100, step=1, y_func=last, forecast=24)
  8. DummyRegressor().predict() on validation windows
  9. Return RMSE + all artefacts needed for agent RMSE comparison
"""
from math import sqrt
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

from src.config import DATA_PATH, TIME_WINDOW, FORECAST_DISTANCE, VALID_TEST_SIZE


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _load_and_prepare(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)

    # Drop row-number index if present
    if "No" in df.columns:
        df.drop("No", axis=1, inplace=True)

    # Build proper datetime index
    df["date"] = pd.to_datetime(
        df["year"].astype(str) + "-" +
        df["month"].astype(str).str.zfill(2) + "-" +
        df["day"].astype(str).str.zfill(2) + " " +
        df["hour"].astype(str).str.zfill(2) + ":00"
    )
    df.set_index("date", inplace=True)
    df["dayofweek"] = df.index.dayofweek + 1   # 1=Mon … 7=Sun

    # Handle missing target values
    df["pm2.5"] = df["pm2.5"].ffill()
    df.dropna(inplace=True)
    return df


def _cyclic_encode(df: pd.DataFrame) -> pd.DataFrame:
    """Encode periodic columns as (sin, cos) pairs. Drop originals."""
    df = df.copy()

    # Direction mapping (ordinal → cyclic)
    DIRECTION_MAP = {
        "N": 1.0, "NE": 2.0, "E": 3.0, "SE": 4.0,
        "S": 5.0, "SW": 6.0, "W": 7.0, "NW": 8.0, "cv": np.nan,
    }

    cyclic_cols = {
        "month":     12,
        "day":       31,
        "hour":      24,
        "dayofweek": 7,
    }
    for col, period in cyclic_cols.items():
        if col in df.columns:
            df[f"{col}_sin"] = np.sin(2 * np.pi * df[col] / period)
            df[f"{col}_cos"] = np.cos(2 * np.pi * df[col] / period)
            df.drop(col, axis=1, inplace=True)

    if "cbwd" in df.columns:
        cbwd_num = df["cbwd"].map(DIRECTION_MAP)
        df["cbwd_sin"] = np.sin(2 * np.pi * cbwd_num / 8)
        df["cbwd_cos"] = np.cos(2 * np.pi * cbwd_num / 8)
        df.drop("cbwd", axis=1, inplace=True)

    # Drop year (not a cyclic feature; not useful for prediction)
    if "year" in df.columns:
        df.drop("year", axis=1, inplace=True)

    return df


def _minmax_scale(
    X: pd.DataFrame,
    normalizers: Optional[dict] = None,
) -> tuple[pd.DataFrame, dict]:
    """
    Fit (if normalizers is None) or apply MinMaxScaler per numeric column.
    Non-numeric columns (e.g. cbwd wind direction strings) are left untouched
    and handled later by _cyclic_encode().
    Returns (scaled_df, normalizers_dict).
    """
    fit = normalizers is None
    if fit:
        normalizers = {}

    X_out = X.copy()
    for col in X.columns:
        if not pd.api.types.is_numeric_dtype(X[col]):
            continue   # skip strings like cbwd — encoded separately
        if fit:
            scaler = MinMaxScaler()
            X_out[col] = scaler.fit_transform(X[[col]])
            normalizers[col] = scaler
        else:
            if col in normalizers:
                X_out[col] = normalizers[col].transform(X[[col]])

    return X_out, normalizers


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def compute_baseline(verbose: bool = True) -> dict:
    """
    Run the full baseline pipeline and return all artefacts.

    Returns
    -------
    dict with keys:
        rmse_normalized      : DummyRegressor RMSE in [0,1] space
        rmse_original_scale  : DummyRegressor RMSE in original units
        normalizers          : {column_name: fitted MinMaxScaler}
        y_valid_rolled       : np.ndarray of ground-truth validation targets
        n_valid_samples      : int
        n_train_samples      : int
    """
    try:
        from seglearn.transform import SegmentXYForecast, last
    except ImportError:
        raise ImportError(
            "seglearn is required for baseline computation. "
            "Run: uv add seglearn"
        )

    if verbose:
        print("[baseline] Loading and preparing data …")
    df = _load_and_prepare(str(DATA_PATH))

    # --- Temporal split (no shuffle) ---
    n        = len(df)
    n_test   = int(n * VALID_TEST_SIZE)
    n_valid  = int(n * VALID_TEST_SIZE)
    n_train  = n - n_valid - n_test

    df_train = df.iloc[:n_train].copy()
    df_valid = df.iloc[n_train : n_train + n_valid].copy()

    # --- Scale features ---
    df_train_s, normalizers = _minmax_scale(df_train)
    df_valid_s, _           = _minmax_scale(df_valid, normalizers)

    # --- Cyclic encoding ---
    df_train_s = _cyclic_encode(df_train_s)
    df_valid_s = _cyclic_encode(df_valid_s)

    # --- Target column (pm2.5, already scaled) ---
    target = "pm2.5"
    y_train = df_train_s[target].values
    y_valid = df_valid_s[target].values
    X_train = df_train_s.values
    X_valid = df_valid_s.values

    if verbose:
        print(f"[baseline] Train: {len(X_train):,} rows | Valid: {len(X_valid):,} rows")
        print(f"[baseline] Building sliding windows (width={TIME_WINDOW}, forecast={FORECAST_DISTANCE}) …")

    # --- Sliding windows ---
    segmenter = SegmentXYForecast(
        width=TIME_WINDOW,
        step=1,
        y_func=last,
        forecast=FORECAST_DISTANCE,
    )

    X_tr_r, y_tr_r, _ = segmenter.fit_transform([X_train], [y_train])
    X_va_r, y_va_r, _ = segmenter.fit_transform([X_valid], [y_valid])

    sh = X_tr_r.shape
    X_tr_flat = X_tr_r.reshape(sh[0], sh[1] * sh[2])
    sh = X_va_r.shape
    X_va_flat = X_va_r.reshape(sh[0], sh[1] * sh[2])

    # --- DummyRegressor ---
    dummy = DummyRegressor(strategy="mean")
    dummy.fit(X_tr_flat, y_tr_r)
    preds = dummy.predict(X_va_flat)

    rmse_norm = sqrt(mean_squared_error(y_va_r, preds))

    # Inverse-transform to original scale
    pm25_scaler = normalizers.get(target)
    if pm25_scaler:
        rmse_orig = float(pm25_scaler.inverse_transform([[rmse_norm]])[0][0])
    else:
        rmse_orig = float("nan")

    if verbose:
        print(f"[baseline] DummyRegressor RMSE (normalized):    {rmse_norm:.4f}")
        print(f"[baseline] DummyRegressor RMSE (original scale): {rmse_orig:.2f} µg/m³")

    # Store original-scale targets for agents that predict in original units
    if pm25_scaler is not None:
        y_valid_original = pm25_scaler.inverse_transform(y_va_r.reshape(-1, 1)).flatten()
    else:
        y_valid_original = y_va_r.copy()

    return {
        "rmse_normalized":     rmse_norm,
        "rmse_original_scale": rmse_orig,
        "normalizers":         normalizers,
        "pm25_scaler":         pm25_scaler,
        "y_valid_rolled":      y_va_r,           # normalized [0,1]
        "y_valid_original":    y_valid_original,  # original µg/m³ scale
        "n_valid_samples":     len(y_va_r),
        "n_train_samples":     len(y_tr_r),
    }
