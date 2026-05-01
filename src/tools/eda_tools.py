"""
Pre-built EDA tools for LangGraph agents.

These tools expose the dataset's statistical properties WITHOUT revealing
its domain identity (no "Beijing", "PM2.5", "pollution", "air quality").
Agents call these to gather information efficiently instead of spending
context window on boilerplate EDA code.

The dataset is loaded once and cached in-process.
"""
import pandas as pd
import numpy as np
from langchain_core.tools import tool

from src.config import DATA_PATH

# ---------------------------------------------------------------------------
# Dataset cache
# ---------------------------------------------------------------------------
_df_cache: pd.DataFrame | None = None


def _get_df() -> pd.DataFrame:
    global _df_cache
    if _df_cache is None:
        _df_cache = pd.read_csv(DATA_PATH)
    return _df_cache.copy()


# ---------------------------------------------------------------------------
# EDA tools
# ---------------------------------------------------------------------------

@tool
def eda_describe() -> str:
    """
    Returns a summary of the time series dataset:
    shape, column names & dtypes, missing value counts per column,
    and descriptive statistics (min, max, mean, std, quartiles).
    """
    df = _get_df()
    lines = [
        f"Shape: {df.shape[0]} rows × {df.shape[1]} columns",
        "",
        "Column dtypes:",
        df.dtypes.to_string(),
        "",
        "Missing values per column:",
        df.isnull().sum().to_string(),
        "",
        "Descriptive statistics:",
        df.describe(include="all").to_string(),
    ]
    return "\n".join(lines)


@tool
def eda_head(n: int = 5) -> str:
    """
    Returns the first n rows of the dataset as a formatted string table.
    Useful for understanding the data structure and value ranges.
    """
    df = _get_df()
    n = max(1, min(n, 50))  # cap at 50 to avoid flooding context
    return df.head(n).to_string()


@tool
def eda_column_info(column: str) -> str:
    """
    Returns detailed statistics for a single column by name.
    For numeric columns: dtype, null count/%, unique values, min, max, mean, std, median.
    For categorical columns: dtype, null count/%, unique values, top 10 value counts.
    Use eda_describe() first to see all column names.
    """
    df = _get_df()
    if column not in df.columns:
        available = ", ".join(df.columns.tolist())
        return f"Column '{column}' not found. Available columns: {available}"

    s = df[column]
    info: dict = {
        "dtype": str(s.dtype),
        "null_count": int(s.isnull().sum()),
        "null_pct": round(float(s.isnull().mean() * 100), 2),
        "unique_values": int(s.nunique()),
    }

    if pd.api.types.is_numeric_dtype(s):
        info.update({
            "min":    round(float(s.min()), 4),
            "max":    round(float(s.max()), 4),
            "mean":   round(float(s.mean()), 4),
            "std":    round(float(s.std()), 4),
            "median": round(float(s.median()), 4),
            "q25":    round(float(s.quantile(0.25)), 4),
            "q75":    round(float(s.quantile(0.75)), 4),
        })
    else:
        info["top_value_counts"] = s.value_counts().head(10).to_dict()

    lines = [f"Column: '{column}'"]
    for k, v in info.items():
        lines.append(f"  {k}: {v}")
    return "\n".join(lines)


@tool
def eda_correlation_matrix() -> str:
    """
    Returns the Pearson correlation matrix for all numeric columns,
    rounded to 3 decimal places. Useful for identifying which features
    are most predictive of the target variable.
    """
    df = _get_df()
    numeric = df.select_dtypes(include="number")
    if numeric.empty:
        return "No numeric columns found."
    return numeric.corr().round(3).to_string()


@tool
def eda_time_index_info() -> str:
    """
    Analyzes the temporal structure of the dataset.
    Reports which columns appear to encode time (year, month, day, hour),
    the inferred measurement frequency, total date range, and row count.
    Does NOT reveal the geographic location or measurement subject.
    """
    df = _get_df()

    time_keywords = ["year", "month", "day", "hour", "date", "time", "minute", "second"]
    time_cols = [
        c for c in df.columns
        if any(kw in c.lower() for kw in time_keywords)
    ]

    lines = [
        f"Total rows: {len(df):,}",
        f"Temporal columns detected: {time_cols}",
    ]

    # Try to infer date range if year/month/day/hour columns exist
    if {"year", "month", "day", "hour"}.issubset(set(df.columns)):
        try:
            first = df[["year", "month", "day", "hour"]].iloc[0]
            last  = df[["year", "month", "day", "hour"]].iloc[-1]
            lines.append(
                f"Date range: {int(first.year)}-{int(first.month):02d}-{int(first.day):02d} "
                f"hour={int(first.hour):02d}  →  "
                f"{int(last.year)}-{int(last.month):02d}-{int(last.day):02d} "
                f"hour={int(last.hour):02d}"
            )
            lines.append("Inferred frequency: hourly (based on 'hour' column ranging 0–23)")
        except Exception:
            pass

    lines.append(
        "Hint: Build a datetime index from these columns before time series analysis."
    )
    return "\n".join(lines)


@tool
def eda_missing_value_pattern() -> str:
    """
    Analyzes the pattern of missing values for the column with the most NaNs
    (likely the prediction target). Reports total missing count and a
    year-by-year breakdown if a 'year' column exists.
    Does NOT reveal the column's real-world meaning.
    """
    df = _get_df()
    null_counts = df.isnull().sum()

    if null_counts.max() == 0:
        return "No missing values detected in any column."

    target_col = null_counts.idxmax()
    total      = int(null_counts[target_col])
    pct        = total / len(df) * 100

    lines = [
        f"Column with most missing values: '{target_col}'",
        f"Total missing: {total:,}  ({pct:.2f}% of rows)",
    ]

    if "year" in df.columns:
        by_year = (
            df.groupby("year")[target_col]
            .apply(lambda x: x.isnull().sum())
            .rename("missing_count")
        )
        lines.append("\nMissing values by year:")
        lines.append(by_year.to_string())

    lines.append(
        "\nSuggestion: Consider forward-filling (ffill) for time-series continuity."
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Convenience list — import this in scenarios
# ---------------------------------------------------------------------------
EDA_TOOLS = [
    eda_describe,
    eda_head,
    eda_column_info,
    eda_correlation_matrix,
    eda_time_index_info,
    eda_missing_value_pattern,
]
