"""
predict.py
Use trained models to forecast cost overrun & delay for new projects.
Run: python predict.py
"""

import joblib
import numpy as np
import pandas as pd

MODEL_DIR = "models"
FEATURES  = [
    "planned_duration_days", "planned_budget", "team_size",
    "scope_change_count", "risk_count_open", "milestone_hit_rate",
    "budget_utilization_mid", "schedule_variance_mid",
    "department_enc", "project_type_enc"
]
DEPT_MAP  = {"IT": 2, "Operations": 3, "Marketing": 1, "HR": 0, "Data": 4}
TYPE_MAP  = {"Software": 2, "Infrastructure": 1, "Analytics": 0, "Process": 3}


def load_models():
    scaler      = joblib.load(f"{MODEL_DIR}/scaler.pkl")
    cost_model  = joblib.load(f"{MODEL_DIR}/cost_overrun_model.pkl")
    delay_model = joblib.load(f"{MODEL_DIR}/delay_days_model.pkl")
    bc_clf      = joblib.load(f"{MODEL_DIR}/budget_exceed_clf.pkl")
    dc_clf      = joblib.load(f"{MODEL_DIR}/delay_clf.pkl")
    return scaler, cost_model, delay_model, bc_clf, dc_clf


def predict_project(
    planned_duration_days: int,
    planned_budget: float,
    team_size: int,
    scope_change_count: int,
    risk_count_open: int,
    milestone_hit_rate: float,
    budget_utilization_mid: float,
    schedule_variance_mid: int,
    department: str = "IT",
    project_type: str = "Software"
) -> dict:
    """
    Returns a dictionary with all forecasts for a single project.
    """
    scaler, cost_model, delay_model, bc_clf, dc_clf = load_models()

    row = pd.DataFrame([{
        "planned_duration_days":  planned_duration_days,
        "planned_budget":         planned_budget,
        "team_size":              team_size,
        "scope_change_count":     scope_change_count,
        "risk_count_open":        risk_count_open,
        "milestone_hit_rate":     milestone_hit_rate,
        "budget_utilization_mid": budget_utilization_mid,
        "schedule_variance_mid":  schedule_variance_mid,
        "department_enc":         DEPT_MAP.get(department, 2),
        "project_type_enc":       TYPE_MAP.get(project_type, 2),
    }], columns=FEATURES)

    X_sc = scaler.transform(row)

    cost_pct     = float(cost_model.predict(X_sc)[0])
    delay_days   = max(0, int(delay_model.predict(X_sc)[0]))
    over_budget  = bool(bc_clf.predict(X_sc)[0])
    will_delay   = bool(dc_clf.predict(X_sc)[0])
    conf_budget  = float(bc_clf.predict_proba(X_sc)[0][1])
    conf_delay   = float(dc_clf.predict_proba(X_sc)[0][1])

    extra_cost   = planned_budget * (cost_pct / 100)

    return {
        "cost_overrun_pct":        round(cost_pct, 2),
        "extra_cost_inr":          round(extra_cost, 2),
        "predicted_delay_days":    delay_days,
        "will_exceed_budget":      over_budget,
        "will_be_delayed":         will_delay,
        "confidence_over_budget":  round(conf_budget * 100, 1),
        "confidence_delay":        round(conf_delay * 100, 1),
        "risk_level": (
            "HIGH"   if over_budget and will_delay else
            "MEDIUM" if over_budget or will_delay  else
            "LOW"
        )
    }


def print_report(project_name: str, result: dict, budget: float):
    print("\n" + "=" * 52)
    print(f"  PROJECT FORECAST REPORT: {project_name}")
    print("=" * 52)
    print(f"  Planned Budget        : ₹{budget:,.0f}")
    print(f"  Cost Overrun %        : {result['cost_overrun_pct']:+.2f}%")
    print(f"  Extra Cost (Est.)     : ₹{result['extra_cost_inr']:,.0f}")
    print(f"  Predicted Delay       : {result['predicted_delay_days']} days")
    print(f"  Will Exceed Budget?   : {'⚠️  YES' if result['will_exceed_budget'] else '✅  NO'}")
    print(f"  Will Be Delayed?      : {'⚠️  YES' if result['will_be_delayed'] else '✅  NO'}")
    print(f"  Budget Risk Score     : {result['confidence_over_budget']}%")
    print(f"  Delay Risk Score      : {result['confidence_delay']}%")
    print(f"  Overall Risk Level    : {result['risk_level']}")
    print("=" * 52)


# ─────────────────────────────────────────────────
# DEMO — 3 sample projects
# ─────────────────────────────────────────────────
if __name__ == "__main__":
    samples = [
        {
            "name": "ERP Upgrade Phase 2",
            "params": dict(planned_duration_days=180, planned_budget=600000,
                           team_size=10, scope_change_count=5, risk_count_open=7,
                           milestone_hit_rate=62.0, budget_utilization_mid=75.0,
                           schedule_variance_mid=-20, department="IT", project_type="Software")
        },
        {
            "name": "Marketing Portal",
            "params": dict(planned_duration_days=90, planned_budget=150000,
                           team_size=5, scope_change_count=1, risk_count_open=2,
                           milestone_hit_rate=88.0, budget_utilization_mid=45.0,
                           schedule_variance_mid=5, department="Marketing", project_type="Software")
        },
        {
            "name": "Data Warehouse Expansion",
            "params": dict(planned_duration_days=240, planned_budget=900000,
                           team_size=14, scope_change_count=3, risk_count_open=4,
                           milestone_hit_rate=75.0, budget_utilization_mid=60.0,
                           schedule_variance_mid=-8, department="Data", project_type="Analytics")
        },
    ]

    for s in samples:
        result = predict_project(**s["params"])
        print_report(s["name"], result, s["params"]["planned_budget"])
