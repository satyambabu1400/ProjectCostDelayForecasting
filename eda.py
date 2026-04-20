"""
eda.py
Exploratory Data Analysis — generates charts for the report.
Run: python eda.py   (after generate_data.py)
"""

import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

df = pd.read_csv("data/project_data.csv")
print(f"Dataset: {df.shape[0]} rows × {df.shape[1]} cols\n")

palette = ["#0A2540", "#1A6DCC", "#00C9A7", "#F59E0B", "#EF4444"]

# ── Plot 1: Distribution of Cost Overrun % ────────────────
fig, ax = plt.subplots(figsize=(7, 4))
ax.hist(df["cost_overrun_pct"], bins=30, color="#1A6DCC", edgecolor="white", alpha=0.85)
ax.axvline(df["cost_overrun_pct"].mean(), color="#EF4444", linestyle="--", lw=1.5, label=f"Mean = {df['cost_overrun_pct'].mean():.1f}%")
ax.set_title("Distribution of Cost Overrun %", fontsize=13, fontweight="bold")
ax.set_xlabel("Cost Overrun (%)"); ax.set_ylabel("Count")
ax.legend(); ax.set_facecolor("#F8FAFF")
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/dist_cost_overrun.png", dpi=150)
plt.close()

# ── Plot 2: Distribution of Delay Days ────────────────────
fig, ax = plt.subplots(figsize=(7, 4))
ax.hist(df["delay_days"], bins=30, color="#00C9A7", edgecolor="white", alpha=0.85)
ax.axvline(df["delay_days"].mean(), color="#EF4444", linestyle="--", lw=1.5, label=f"Mean = {df['delay_days'].mean():.1f} days")
ax.set_title("Distribution of Project Delay (Days)", fontsize=13, fontweight="bold")
ax.set_xlabel("Delay (Days)"); ax.set_ylabel("Count")
ax.legend(); ax.set_facecolor("#F8FAFF")
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/dist_delay_days.png", dpi=150)
plt.close()

# ── Plot 3: Correlation Heatmap ────────────────────────────
num_cols = ["planned_duration_days","planned_budget","team_size",
            "scope_change_count","risk_count_open","milestone_hit_rate",
            "budget_utilization_mid","cost_overrun_pct","delay_days"]
fig, ax = plt.subplots(figsize=(9, 7))
corr = df[num_cols].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="Blues",
            linewidths=0.5, ax=ax, annot_kws={"size": 8})
ax.set_title("Feature Correlation Heatmap", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/correlation_heatmap.png", dpi=150)
plt.close()

# ── Plot 4: Scope Changes vs Cost Overrun ──────────────────
fig, ax = plt.subplots(figsize=(7, 4))
for dept, color in zip(df["department"].unique(), palette):
    sub = df[df["department"] == dept]
    ax.scatter(sub["scope_change_count"], sub["cost_overrun_pct"],
               alpha=0.5, s=20, label=dept, color=color)
ax.set_title("Scope Change Count vs Cost Overrun %", fontsize=13, fontweight="bold")
ax.set_xlabel("Scope Change Count"); ax.set_ylabel("Cost Overrun (%)")
ax.legend(title="Department", fontsize=8)
ax.set_facecolor("#F8FAFF")
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/scope_vs_cost.png", dpi=150)
plt.close()

# ── Plot 5: Risk Count vs Delay Days ──────────────────────
fig, ax = plt.subplots(figsize=(7, 4))
ax.scatter(df["risk_count_open"], df["delay_days"],
           alpha=0.4, s=20, color="#F59E0B")
m, b = np.polyfit(df["risk_count_open"], df["delay_days"], 1)
xs = np.linspace(df["risk_count_open"].min(), df["risk_count_open"].max(), 100)
ax.plot(xs, m*xs + b, "r--", lw=1.5, label="Trend")
ax.set_title("Open Risk Count vs Delay Days", fontsize=13, fontweight="bold")
ax.set_xlabel("Open Risks"); ax.set_ylabel("Delay (Days)")
ax.legend(); ax.set_facecolor("#F8FAFF")
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/risk_vs_delay.png", dpi=150)
plt.close()

# ── Plot 6: Class Balance ──────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(8, 4))
for ax, col, title, colors in zip(
    axes,
    ["will_exceed_budget", "will_be_delayed"],
    ["Will Exceed Budget?", "Will Be Delayed?"],
    [["#00C9A7","#EF4444"], ["#1A6DCC","#F59E0B"]]
):
    counts = df[col].value_counts()
    ax.pie(counts, labels=["No","Yes"], autopct="%1.1f%%",
           colors=colors, startangle=90, textprops={"fontsize":10})
    ax.set_title(title, fontsize=11, fontweight="bold")
plt.suptitle("Class Distribution", fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/class_balance.png", dpi=150)
plt.close()

print("✅ EDA charts saved to 'outputs/'")
print("   Files: dist_cost_overrun.png | dist_delay_days.png | correlation_heatmap.png")
print("          scope_vs_cost.png | risk_vs_delay.png | class_balance.png")
