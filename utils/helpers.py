"""
utils/helpers.py
Common helper functions used across the project.
"""

import pandas as pd
import numpy as np


def calculate_risk_score(probability: float, impact: int) -> float:
    """Calculate risk score = probability × impact (impact: 1–10)."""
    return round(probability * impact, 2)


def budget_variance(planned: float, actual: float) -> dict:
    """Return variance amount and percentage."""
    variance     = actual - planned
    variance_pct = (variance / planned) * 100 if planned else 0
    return {
        "variance_amount": round(variance, 2),
        "variance_pct":    round(variance_pct, 2),
        "status":          "Over Budget" if variance > 0 else "Under Budget"
    }


def schedule_variance_days(planned_end: str, actual_end: str) -> int:
    """Return delay in days (positive = delayed, negative = early)."""
    from datetime import datetime
    fmt = "%Y-%m-%d"
    d1  = datetime.strptime(planned_end, fmt)
    d2  = datetime.strptime(actual_end,  fmt)
    return (d2 - d1).days


def categorize_risk_level(risk_score: float) -> str:
    """Categorize risk score into Low / Medium / High / Critical."""
    if risk_score <= 2:   return "Low"
    if risk_score <= 5:   return "Medium"
    if risk_score <= 8:   return "High"
    return "Critical"


def project_health_index(
    milestone_hit_rate: float,
    budget_utilization: float,
    risk_count_open:    int,
    scope_change_count: int
) -> float:
    """
    Returns a 0–100 health score.
    Higher is better.
    """
    score = (
        0.35 * milestone_hit_rate
        + 0.25 * max(0, 100 - abs(budget_utilization - 80))
        + 0.20 * max(0, 100 - risk_count_open * 5)
        + 0.20 * max(0, 100 - scope_change_count * 8)
    )
    return round(np.clip(score, 0, 100), 2)


def summarize_dataset(df: pd.DataFrame) -> None:
    """Print a quick EDA summary of the dataset."""
    print("\n── Dataset Summary ──────────────────────────────")
    print(f"  Shape         : {df.shape}")
    print(f"  Missing values: {df.isnull().sum().sum()}")
    print(f"  Numeric cols  : {df.select_dtypes(include='number').shape[1]}")
    print(f"  Object cols   : {df.select_dtypes(include='object').shape[1]}")
    print("\n  Descriptive statistics (numeric):")
    print(df.describe().round(2).to_string())
    print("─────────────────────────────────────────────────\n")


if __name__ == "__main__":
    # Quick sanity tests
    print(calculate_risk_score(0.7, 8))           # 5.6
    print(budget_variance(500000, 580000))         # Over Budget, 16%
    print(schedule_variance_days("2023-07-10", "2023-08-15"))  # 36 days
    print(categorize_risk_level(7.2))              # High
    print(project_health_index(72, 85, 4, 3))     # ~68.x
