"""
RMSE calculation utilities.

Handles normalized-space RMSE and inverse-transformation to original scale.
Gracefully handles length mismatches between ground truth and agent predictions.
"""
from math import sqrt
from typing import Optional
import numpy as np
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import MinMaxScaler


def compute_rmse(
    y_true: list | np.ndarray,
    y_pred: list | np.ndarray,
    normalizer: Optional[MinMaxScaler] = None,
) -> dict:
    """
    Compute RMSE between ground-truth and agent predictions.

    Parameters
    ----------
    y_true      : Ground-truth values (in normalized [0,1] space if normalizer given)
    y_pred      : Agent predictions (same space as y_true)
    normalizer  : Fitted MinMaxScaler for the target column.
                  If provided, also returns RMSE in original scale.

    Returns
    -------
    dict with keys:
        rmse_normalized     : RMSE in the normalized space
        rmse_original_scale : RMSE in original units (only if normalizer given)
        n_samples_used      : Number of samples actually compared
        length_mismatch     : True if lengths differed (truncated to shorter)
    """
    y_true = np.array(y_true, dtype=float).flatten()
    y_pred = np.array(y_pred, dtype=float).flatten()

    length_mismatch = len(y_true) != len(y_pred)
    if length_mismatch:
        min_len = min(len(y_true), len(y_pred))
        y_true  = y_true[:min_len]
        y_pred  = y_pred[:min_len]

    rmse_norm = sqrt(mean_squared_error(y_true, y_pred))

    result = {
        "rmse_normalized":  round(rmse_norm, 6),
        "n_samples_used":   len(y_true),
        "length_mismatch":  length_mismatch,
    }

    if normalizer is not None:
        try:
            # Inverse-transform the RMSE value as a single point
            rmse_orig = float(
                normalizer.inverse_transform([[rmse_norm]])[0][0]
            )
            result["rmse_original_scale"] = round(rmse_orig, 4)
        except Exception as e:
            result["rmse_original_scale_error"] = str(e)

    return result


def compute_rmse_auto_scale(predictions: list, baseline: dict) -> dict:
    """
    Compare agent predictions to baseline ground truth, auto-detecting scale.

    If max(predictions) > 5.0 the predictions are assumed to be in original
    µg/m³ units and compared to baseline['y_valid_original'].  Otherwise they
    are treated as normalized [0,1] and compared to baseline['y_valid_rolled'].

    Returns the same dict as compute_rmse(), always keyed by 'rmse_normalized'
    (the value that is directly comparable to baseline['rmse_normalized']).
    """
    preds = np.array(predictions, dtype=float).flatten()
    if preds.size == 0:
        return {"rmse_normalized": None}

    if preds.max() > 5.0:
        # Original scale predictions — normalise before comparison so the
        # result is directly comparable to baseline['rmse_normalized'].
        pm25_scaler = baseline.get("pm25_scaler")
        if pm25_scaler is not None:
            preds_norm = pm25_scaler.transform(preds.reshape(-1, 1)).flatten()
        else:
            preds_norm = preds
        y_true = baseline["y_valid_rolled"]
        return compute_rmse(y_true, preds_norm, normalizer=pm25_scaler)
    else:
        y_true = baseline["y_valid_rolled"]
        return compute_rmse(y_true, preds, normalizer=baseline.get("pm25_scaler"))


def compare_to_baseline(agent_rmse: float, baseline_rmse: float) -> dict:
    """
    Returns improvement/degradation of agent vs. DummyRegressor baseline.

    Returns
    -------
    dict with:
        vs_baseline_pct : negative = improvement, positive = worse than baseline
        direction       : "better" | "worse" | "equal"
    """
    if baseline_rmse == 0:
        return {"vs_baseline_pct": 0.0, "direction": "equal"}

    pct = (agent_rmse - baseline_rmse) / baseline_rmse * 100
    direction = "better" if pct < -0.01 else ("worse" if pct > 0.01 else "equal")

    return {
        "vs_baseline_pct": round(pct, 2),
        "direction":        direction,
    }
