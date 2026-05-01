"""
Pre-compute EDA results programmatically and return as a formatted string.

Used by Scenarios 11 & 12 (EDA-preloaded local model variants).
The agent receives the full EDA context in its initial task prompt
instead of being given EDA tools — saving precious context window tokens.

Dataset identity is deliberately hidden: no "Beijing", "PM2.5", "pollution"
or "air quality" terms appear in the output.
"""
import numpy as np
import pandas as pd

from src.config import DATA_PATH


def compute_eda_context(verbose: bool = False) -> str:
    """
    Run all standard EDA on the dataset and return a formatted string
    suitable for injection into an agent's initial HumanMessage prompt.

    Hides dataset identity. Uses generic language: "target column",
    "categorical column", "time series dataset".
    """
    df = pd.read_csv(DATA_PATH)

    # Drop row-number index if present
    if "No" in df.columns:
        df.drop("No", axis=1, inplace=True)

    # Build datetime index
    df["date"] = pd.to_datetime(
        df["year"].astype(str) + "-" +
        df["month"].astype(str).str.zfill(2) + "-" +
        df["day"].astype(str).str.zfill(2) + " " +
        df["hour"].astype(str).str.zfill(2) + ":00"
    )
    df.set_index("date", inplace=True)

    # Identify types
    numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    categorical_cols = [c for c in df.columns if df[c].dtype == object]

    # Identify target (first column with notable NaN count among numeric)
    missing = df.isnull().sum()
    target_col = missing[missing > 0].index[0] if any(missing > 0) else numeric_cols[0]

    lines = []

    lines.append("=" * 60)
    lines.append("DATA OVERVIEW (pre-computed — no need to re-run EDA)")
    lines.append("=" * 60)

    lines.append(f"\nShape: {df.shape[0]:,} rows × {df.shape[1]} columns")
    lines.append(f"Date range: {df.index[0]} to {df.index[-1]} (hourly frequency)")
    lines.append(f"Total hours: {len(df):,}")

    lines.append(f"\nColumns ({df.shape[1]} total):")
    for col in df.columns:
        dtype = str(df[col].dtype)
        n_null = df[col].isnull().sum()
        null_pct = 100 * n_null / len(df)
        note = f"  ← {n_null:,} missing ({null_pct:.1f}%)" if n_null > 0 else ""
        lines.append(f"  {col:20s}  {dtype:10s}{note}")

    lines.append(f"\nTarget column (has missing values): '{target_col}'")
    lines.append(f"  Missing: {missing[target_col]:,} rows ({100*missing[target_col]/len(df):.1f}%)")
    lines.append(f"  → Forward-fill NaN before modelling")

    lines.append(f"\nCategorical column(s): {categorical_cols}")
    for c in categorical_cols:
        uniq = sorted(df[c].dropna().unique().tolist())
        lines.append(f"  '{c}' unique values ({len(uniq)}): {uniq}")
    lines.append(f"  → Encode categoricals with ordinal mapping + sin/cos cyclic encoding")

    lines.append(f"\nNumeric summary:")
    desc = df[numeric_cols].describe().round(3)
    lines.append(desc.to_string())

    lines.append(f"\nPearson correlation with target ('{target_col}'):")
    corr = df[numeric_cols].corr()[target_col].sort_values(ascending=False).round(3)
    lines.append(corr.to_string())

    lines.append(f"\nCyclic columns (encode with sin/cos):")
    cyclic_candidates = {
        "month": 12, "day": 31, "hour": 24,
    }
    for col, period in cyclic_candidates.items():
        if col in df.columns:
            lines.append(f"  '{col}' (period={period}): sin/cos → '{col}_sin', '{col}_cos'")
    if "year" in df.columns:
        lines.append(f"  'year' → DROP (not a cyclic feature)")

    lines.append(f"\nRecommended pipeline:")
    lines.append(f"  1. Forward-fill target column ('{target_col}')")
    lines.append(f"  2. Drop remaining NaN rows")
    lines.append(f"  3. Add day-of-week feature (from datetime index)")
    lines.append(f"  4. MinMax normalize all numeric columns (fit on train only)")
    lines.append(f"  5. Cyclic encoding: month, day, hour, day-of-week + categorical columns")
    lines.append(f"  6. Temporal 80/10/10 split (no shuffle)")
    lines.append(f"  7. Build sliding windows: lookback=100 hours, forecast=24 hours")
    lines.append(f"  8. Train regressor, predict on validation set")

    lines.append(f"\nSplit sizes (approximate):")
    n = len(df.dropna(subset=[target_col]))
    n_test  = int(n * 0.1)
    n_valid = int(n * 0.1)
    n_train = n - n_test - n_valid
    lines.append(f"  Train : {n_train:,} rows")
    lines.append(f"  Valid : {n_valid:,} rows")
    lines.append(f"  Test  : {n_test:,}  rows")
    lines.append(f"  (After 100-step window: ~{max(0, n_valid-100):,} validation windows)")

    lines.append("=" * 60)

    result = "\n".join(lines)
    if verbose:
        print(result)
    return result


if __name__ == "__main__":
    print(compute_eda_context(verbose=True))