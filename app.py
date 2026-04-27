"""
app.py - Flask Web Application
Predictive Analytics for Project Cost & Delay Forecasting
"""

from flask import Flask, render_template, request, jsonify
import joblib
import numpy as np
import os

app = Flask(__name__)

# Load models
MODEL_DIR = "models"
DEPT_MAP  = {"IT": 2, "Operations": 3, "Marketing": 1, "HR": 0, "Data": 4}
TYPE_MAP  = {"Software": 2, "Infrastructure": 1, "Analytics": 0, "Process": 3}

def load_models():
    scaler      = joblib.load(f"{MODEL_DIR}/scaler.pkl")
    cost_model  = joblib.load(f"{MODEL_DIR}/cost_overrun_model.pkl")
    delay_model = joblib.load(f"{MODEL_DIR}/delay_days_model.pkl")
    bc_clf      = joblib.load(f"{MODEL_DIR}/budget_exceed_clf.pkl")
    dc_clf      = joblib.load(f"{MODEL_DIR}/delay_clf.pkl")
    return scaler, cost_model, delay_model, bc_clf, dc_clf

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()

        features = np.array([[
            float(data["planned_duration_days"]),
            float(data["planned_budget"]),
            float(data["team_size"]),
            float(data["scope_change_count"]),
            float(data["risk_count_open"]),
            float(data["milestone_hit_rate"]),
            float(data["budget_utilization_mid"]),
            float(data["schedule_variance_mid"]),
            float(DEPT_MAP.get(data["department"], 2)),
            float(TYPE_MAP.get(data["project_type"], 2)),
        ]])

        scaler, cost_model, delay_model, bc_clf, dc_clf = load_models()
        X = scaler.transform(features)

        cost_pct    = float(cost_model.predict(X)[0])
        delay_days  = max(0, int(delay_model.predict(X)[0]))
        over_budget = bool(bc_clf.predict(X)[0])
        will_delay  = bool(dc_clf.predict(X)[0])
        conf_budget = float(bc_clf.predict_proba(X)[0][1]) * 100
        conf_delay  = float(dc_clf.predict_proba(X)[0][1]) * 100
        extra_cost  = float(data["planned_budget"]) * (cost_pct / 100)

        risk_level = (
            "HIGH"   if over_budget and will_delay else
            "MEDIUM" if over_budget or will_delay  else
            "LOW"
        )

        return jsonify({
            "success":         True,
            "cost_overrun_pct": round(cost_pct, 2),
            "extra_cost":      round(extra_cost, 2),
            "delay_days":      delay_days,
            "over_budget":     over_budget,
            "will_delay":      will_delay,
            "conf_budget":     round(conf_budget, 1),
            "conf_delay":      round(conf_delay, 1),
            "risk_level":      risk_level,
        })

    except Exception as e:
        return jsonify({"success": False, "error": str(e)})

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
