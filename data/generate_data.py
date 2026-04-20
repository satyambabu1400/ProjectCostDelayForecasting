"""
generate_data.py
Generates synthetic project dataset for ML model training.
Run this FIRST before training the model.
"""

import pandas as pd
import numpy as np
import os

np.random.seed(42)
N = 500  # Number of synthetic projects

def generate_dataset(n=N):
    data = {
        "project_id":           range(1, n + 1),
        "planned_duration_days": np.random.randint(30, 365, n),
        "planned_budget":        np.random.randint(50000, 2000000, n),
        "team_size":             np.random.randint(3, 25, n),
        "scope_change_count":    np.random.randint(0, 10, n),
        "risk_count_open":       np.random.randint(0, 15, n),
        "milestone_hit_rate":    np.round(np.random.uniform(40, 100, n), 2),
        "budget_utilization_mid":np.round(np.random.uniform(30, 130, n), 2),
        "schedule_variance_mid": np.random.randint(-30, 30, n),
        "department":            np.random.choice(["IT", "Operations", "Marketing", "HR", "Data"], n),
        "project_type":          np.random.choice(["Software", "Infrastructure", "Analytics", "Process"], n),
    }
    df = pd.DataFrame(data)

    # ---- Target 1: Cost Overrun % ----
    cost_overrun = (
        0.05 * df["scope_change_count"]
        + 0.03 * df["risk_count_open"]
        - 0.002 * df["milestone_hit_rate"]
        + 0.004 * np.maximum(0, df["budget_utilization_mid"] - 70)
        + np.random.normal(0, 0.05, n)
    )
    df["cost_overrun_pct"] = np.round(np.clip(cost_overrun * 100, -10, 60), 2)

    # ---- Target 2: Delay Days ----
    delay_days = (
        2.0 * df["scope_change_count"]
        + 1.5 * df["risk_count_open"]
        - 0.3 * df["milestone_hit_rate"]
        + 0.5 * np.maximum(0, -df["schedule_variance_mid"])
        + np.random.normal(0, 5, n)
    )
    df["delay_days"] = np.round(np.clip(delay_days, 0, 120)).astype(int)

    # ---- Binary targets ----
    df["will_exceed_budget"] = (df["cost_overrun_pct"] > 10).astype(int)
    df["will_be_delayed"]    = (df["delay_days"] > 14).astype(int)

    return df

if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    df = generate_dataset()
    df.to_csv("data/project_data.csv", index=False)
    print(f"✅ Dataset generated: {len(df)} records")
    print(f"   Budget Overrun cases : {df['will_exceed_budget'].sum()} ({df['will_exceed_budget'].mean()*100:.1f}%)")
    print(f"   Delayed cases        : {df['will_be_delayed'].sum()} ({df['will_be_delayed'].mean()*100:.1f}%)")
    print(f"\nSample data:\n{df.head(3).to_string()}")
