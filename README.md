# 🔮 Predictive Analytics for Project Cost & Delay Forecasting

<div align="center">

![Python](https://img.shields.io/badge/Python-3.14-blue?style=for-the-badge&logo=python)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.8.0-orange?style=for-the-badge&logo=scikit-learn)
![MySQL](https://img.shields.io/badge/MySQL-8.0-blue?style=for-the-badge&logo=mysql)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)
🌐 **Live Demo:** https://projectcostdelayforecasting.onrender.com

**A Machine Learning-powered system to predict project cost overruns and schedule delays before they happen.**

*Submitted by: **Satyam Babu** | Reg. No.: 12211714 | Roll No.: 06 | Course: CSE435*
*Supervised by: Ms. Shivani Sharma | Lovely Professional University*

</div>

---

## 📌 Table of Contents
- [Overview](#overview)
- [Problem Statement](#problem-statement)
- [Features](#features)
- [Project Structure](#project-structure)
- [Technologies Used](#technologies-used)
- [ML Models](#ml-models)
- [Results](#results)
- [Installation & Setup](#installation--setup)
- [How to Run](#how-to-run)
- [Database Schema](#database-schema)
- [Output Charts](#output-charts)

---

## 🎯 Overview

This project builds an intelligent predictive system that uses Machine Learning to:
- **Predict cost overrun percentage** — how much over budget a project will go
- **Predict delay days** — how many days late the project will finish
- **Classify risk level** — LOW, MEDIUM, or HIGH
- **Binary alerts** — Will it exceed budget? Will it be delayed?

---

## ❗ Problem Statement

Over **70% of projects** exceed their original budget and **50% miss deadlines**. Traditional project management tools are reactive — they detect problems **after** they occur. This system enables **proactive management** by predicting failures before they happen.

| Problem | Impact |
|---------|--------|
| Budget Overruns | Financial losses, resource strain |
| Schedule Delays | Missed deadlines, client dissatisfaction |
| No Early Warnings | Reactive management, no preventive action |

---

## ✨ Features

- ✅ Predicts **cost overrun %** with 91% R² accuracy
- ✅ Predicts **delay days** for any project
- ✅ Classifies projects as **LOW / MEDIUM / HIGH** risk
- ✅ **97% accuracy** in budget overrun classification
- ✅ Generates **9 analytical charts** automatically
- ✅ Complete **MySQL database** with 7 tables
- ✅ Saves trained models as **.pkl files** for reuse

---

## 📁 Project Structure

```
ProjectCostDelayForecasting/
│
├── 📂 data/
│   ├── generate_data.py          # Generate 500-project synthetic dataset
│   └── project_data.csv          # Auto-generated training dataset
│
├── 📂 models/
│   ├── train_model.py            # Train all 4 ML models
│   ├── cost_overrun_model.pkl    # Saved Random Forest model
│   ├── delay_days_model.pkl      # Saved delay prediction model
│   ├── budget_exceed_clf.pkl     # Budget classifier
│   ├── delay_clf.pkl             # Delay classifier
│   └── scaler.pkl                # Feature scaler
│
├── 📂 database/
│   └── schema.sql                # MySQL database schema (7 tables)
│
├── 📂 outputs/                   # Auto-generated charts & plots
│   ├── feature_importance.png
│   ├── confusion_matrix.png
│   ├── actual_vs_predicted.png
│   ├── correlation_heatmap.png
│   ├── dist_cost_overrun.png
│   ├── dist_delay_days.png
│   ├── class_balance.png
│   ├── scope_vs_cost.png
│   └── risk_vs_delay.png
│
├── 📂 utils/
│   └── helpers.py                # Utility functions
│
├── 📂 config/
│   └── config.py                 # Database & model configuration
│
├── eda.py                        # Exploratory Data Analysis
├── predict.py                    # Run predictions on new projects
├── requirements.txt              # Python dependencies
├── .gitignore                    # Git ignore rules
└── README.md                     # Project documentation
```

---

## 🛠️ Technologies Used

| Category | Technology | Purpose |
|----------|-----------|---------|
| Language | Python 3.14 | Core programming |
| ML Library | Scikit-learn | Model training |
| ML Library | XGBoost | Best performance model |
| Data | Pandas, NumPy | Data manipulation |
| Visualization | Matplotlib, Seaborn | Charts & plots |
| Database | MySQL | Data storage |
| Model Saving | Joblib | Save/load .pkl models |
| Dashboard | Power BI / Tableau | Interactive dashboards |
| IDE | VS Code | Development environment |

---

## 🤖 ML Models

| Model | Type | Use Case |
|-------|------|----------|
| Linear Regression | Baseline | Cost overrun % prediction |
| Decision Tree | Baseline | Classification & regression |
| Random Forest | Advanced | Best overall performance |
| XGBoost | Advanced | Highest accuracy |

### Feature Importance
Top features affecting predictions:
1. `scope_change_count` — Number of scope changes
2. `risk_count_open` — Number of open risks
3. `milestone_hit_rate` — % of milestones hit on time
4. `budget_utilization_mid` — Budget used at midpoint
5. `schedule_variance_mid` — Days ahead/behind schedule

---

## 📊 Results

### Regression Performance

| Model | MAE | RMSE | R² Score |
|-------|-----|------|----------|
| Linear Regression | 4.68 | 5.88 | 0.9080 |
| Decision Tree | 5.89 | 7.96 | 0.8313 |
| **Random Forest** ✅ | **4.40** | **5.69** | **0.9140** |

### Classification Performance

| Model | Task | Accuracy | AUC |
|-------|------|----------|-----|
| Logistic Regression | Budget | 99.00% | 1.0000 |
| **Random Forest** ✅ | **Budget** | **97.00%** | **0.9978** |
| Random Forest | Delay | 89.00% | 0.8754 |

---

## ⚙️ Installation & Setup

### 1. Clone the Repository
```bash
git clone https://github.com/satyambabu1400/ProjectCostDelayForecasting.git
cd ProjectCostDelayForecasting
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Setup MySQL Database
```bash
mysql -u root -p < database/schema.sql
```

---

## 🚀 How to Run

Run these commands **in order**:

```bash
# Step 1 — Generate Dataset
python data/generate_data.py

# Step 2 — Exploratory Data Analysis (generates 6 charts)
python eda.py

# Step 3 — Train ML Models
python models/train_model.py

# Step 4 — Run Predictions
python predict.py
```

### Sample Prediction Output
```
====================================================
  PROJECT FORECAST REPORT: ERP Upgrade Phase 2
====================================================
  Planned Budget        : ₹600,000
  Cost Overrun %        : +37.10%
  Extra Cost (Est.)     : ₹222,615
  Predicted Delay       : 8 days
  Will Exceed Budget?   : ⚠️  YES
  Overall Risk Level    : MEDIUM
====================================================
```

---

## 🗄️ Database Schema

7 interconnected MySQL tables:

```
projects ──┬── tasks ──── task_resource ── resources
           ├── risks
           ├── predictions
           └── historical_metrics
```

| Table | Description |
|-------|-------------|
| `projects` | Master project data |
| `tasks` | Task-level tracking |
| `risks` | Risk register |
| `resources` | Team members |
| `task_resource` | Resource assignments |
| `predictions` | ML model outputs |
| `historical_metrics` | Training data metrics |

---

## 📈 Output Charts

The system auto-generates 9 charts in `outputs/` folder:

| Chart | Description |
|-------|-------------|
| `feature_importance.png` | Which features affect predictions most |
| `confusion_matrix.png` | Classification accuracy matrix |
| `actual_vs_predicted.png` | Regression accuracy scatter plot |
| `correlation_heatmap.png` | Feature correlation analysis |
| `dist_cost_overrun.png` | Distribution of cost overruns |
| `dist_delay_days.png` | Distribution of project delays |
| `class_balance.png` | Class distribution pie charts |
| `scope_vs_cost.png` | Scope changes vs cost overrun |
| `risk_vs_delay.png` | Risk count vs delay days |

---

## 👨‍💻 Author

**Satyam Babu**
- Registration No.: 12211714
- Roll No.: 06
- Course: CSE435
- University: Lovely Professional University
- Supervisor: Ms. Shivani Sharma

---

<div align="center">
⭐ If you found this project helpful, please give it a star!
</div>
