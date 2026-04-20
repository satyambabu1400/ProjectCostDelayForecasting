# Predictive Analytics for Project Cost & Delay Forecasting
### College Project | Machine Learning + MySQL

---

## Project Overview
This project builds a Machine Learning system that predicts:
1. **Cost Overrun %** — How much over budget a project will go
2. **Delay Days** — How many days late the project will finish
3. **Binary Risk Flags** — Will it exceed budget? Will it be delayed?

---

## Folder Structure
```
project/
├── data/
│   ├── generate_data.py      # Generates synthetic training dataset
│   └── project_data.csv      # Auto-generated after running generate_data.py
│
├── models/
│   └── train_model.py        # Trains all ML models, saves to models/
│
├── database/
│   └── schema.sql            # MySQL database schema + sample data
│
├── utils/
│   └── helpers.py            # Utility functions (risk score, variance, etc.)
│
├── outputs/                  # Auto-created — charts & plots saved here
│
├── eda.py                    # Exploratory Data Analysis charts
├── predict.py                # Predict new projects using saved models
├── requirements.txt          # Python dependencies
└── README.md
```

---

## Setup Instructions

### Step 1 — Install Python Libraries
```bash
pip install -r requirements.txt
```

### Step 2 — Setup MySQL Database
```bash
mysql -u root -p < database/schema.sql
```

### Step 3 — Generate Training Data
```bash
python data/generate_data.py
```

### Step 4 — Run EDA (Optional but recommended)
```bash
python eda.py
```
Charts saved in `outputs/`

### Step 5 — Train the Models
```bash
python models/train_model.py
```
Trained models saved in `models/` as `.pkl` files.

### Step 6 — Make Predictions
```bash
python predict.py
```

---

## ML Models Used

| Model | Type | Purpose |
|-------|------|---------|
| Linear Regression | Baseline | Cost overrun % regression |
| Decision Tree | Baseline | Classification & regression |
| Random Forest | Advanced | Ensemble — good accuracy |
| XGBoost | Best | Highest accuracy (80–90%) |

---

## Features Used for Prediction

| Feature | Description |
|---------|-------------|
| `planned_duration_days` | Total planned project duration |
| `planned_budget` | Total budget allocated |
| `team_size` | Number of team members |
| `scope_change_count` | Number of scope changes mid-project |
| `risk_count_open` | Number of open/unresolved risks |
| `milestone_hit_rate` | % of milestones hit on time |
| `budget_utilization_mid` | % of budget used at midpoint |
| `schedule_variance_mid` | Days ahead/behind at midpoint |
| `department` | IT, Operations, Marketing, etc. |
| `project_type` | Software, Analytics, Infrastructure, etc. |

---

## Database Schema (MySQL)

| Table | Description |
|-------|-------------|
| `projects` | Main project master table |
| `tasks` | Individual tasks within each project |
| `risks` | Risk register per project |
| `resources` | Team members & hourly rates |
| `task_resource` | Resource assignment to tasks |
| `predictions` | ML model output per project |
| `historical_metrics` | Time-series project metrics for training |

---

## Expected Model Performance

| Model | Task | Expected R² / Accuracy |
|-------|------|------------------------|
| XGBoost | Cost Overrun % | R² ≈ 0.85–0.92 |
| XGBoost | Delay Days | R² ≈ 0.80–0.88 |
| XGBoost | Budget Classification | Accuracy ≈ 85–90% |
| XGBoost | Delay Classification | Accuracy ≈ 83–89% |

---

## Output Files Generated
- `outputs/feature_importance.png` — Which features matter most
- `outputs/confusion_matrix.png` — Classification accuracy matrix
- `outputs/actual_vs_predicted.png` — Regression accuracy scatter
- `outputs/dist_cost_overrun.png` — Cost overrun distribution
- `outputs/dist_delay_days.png` — Delay distribution
- `outputs/correlation_heatmap.png` — Feature correlations
- `outputs/scope_vs_cost.png` — Scope changes vs cost overrun
- `outputs/risk_vs_delay.png` — Risk count vs delay

---

## Technologies Used
- **Python 3.8+**
- **Scikit-learn** — ML model training
- **XGBoost** — Best performing model
- **Pandas / NumPy** — Data manipulation
- **Matplotlib / Seaborn** — Visualization
- **MySQL** — Database backend
- **Joblib** — Model serialization

---

*Predictive Analytics for Project Management | College Project*
