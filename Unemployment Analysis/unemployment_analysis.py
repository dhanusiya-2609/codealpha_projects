"""
TASK 2: Unemployment Analysis with Python
CodeAlpha Data Science Internship
-----------------------------------
Dataset   : Unemployment in India.csv  &  Unemployment_Rate_upto_11_2020.csv
Libraries : pandas, matplotlib (lightweight — no heavy deps)
Goal      : Analyze unemployment trends, investigate Covid-19 impact,
            identify seasonal patterns, and present policy-relevant insights.
"""

import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))

# ─────────────────────────────────────────────
# 1. Load Data
# ─────────────────────────────────────────────
df_india = pd.read_csv(os.path.join(BASE, "Unemployment in India.csv"))
df_rate  = pd.read_csv(os.path.join(BASE, "Unemployment_Rate_upto_11_2020.csv"))

# Standardise column names
df_india.columns  = df_india.columns.str.strip()
df_rate.columns   = df_rate.columns.str.strip()

print("=" * 60)
print("TASK 2 — Unemployment Analysis with Python")
print("=" * 60)
print(f"\n[Dataset 1] Shape: {df_india.shape}  |  Cols: {list(df_india.columns)}")
print(f"[Dataset 2] Shape: {df_rate.shape}   |  Cols: {list(df_rate.columns)}")

# ─────────────────────────────────────────────
# 2. Dataset 1 — Unemployment in India (state-level)
# ─────────────────────────────────────────────
df_india["Date"] = pd.to_datetime(df_india["Date"].str.strip(), dayfirst=True, errors="coerce")
df_india.dropna(subset=["Date"], inplace=True)
df_india["Month"] = df_india["Date"].dt.to_period("M")

unemp_col  = "Estimated Unemployment Rate (%)"
employ_col = "Estimated Employed"
labour_col = "Estimated Labour Participation Rate (%)"

print(f"\nMissing values (Dataset 1):\n{df_india[[unemp_col, employ_col, labour_col]].isnull().sum()}")
print(f"\nStatistical summary:\n{df_india[[unemp_col, employ_col, labour_col]].describe().round(2)}")

# ─────────────────────────────────────────────
# 3. Dataset 2 — Unemployment Rate upto Nov 2020 (national+geo)
# ─────────────────────────────────────────────
df_rate["Date"] = pd.to_datetime(df_rate["Date"].str.strip(), dayfirst=True, errors="coerce")
df_rate.dropna(subset=["Date"], inplace=True)
df_rate["Month"] = df_rate["Date"].dt.to_period("M")

# ─────────────────────────────────────────────
# 4. FIGURE 1 — National Unemployment Trend (line)
# ─────────────────────────────────────────────
# Use Dataset 1 (full India) — national monthly average
nat_trend = (
    df_india.groupby("Month")[unemp_col]
    .mean()
    .reset_index()
    .sort_values("Month")
)
nat_trend["Date_dt"] = nat_trend["Month"].dt.to_timestamp()

fig, ax = plt.subplots(figsize=(12, 5))
ax.plot(nat_trend["Date_dt"], nat_trend[unemp_col],
        color="#d62728", linewidth=2, marker="o", markersize=5)
ax.fill_between(nat_trend["Date_dt"], nat_trend[unemp_col],
                alpha=0.15, color="#d62728")

# Shade Covid period (approx. Mar 2020 – Sep 2020)
covid_start = pd.Timestamp("2020-03-01")
covid_end   = pd.Timestamp("2020-09-30")
ax.axvspan(covid_start, covid_end, alpha=0.12, color="orange", label="Covid-19 Period")
ax.axvline(covid_start, color="orange", linestyle="--", linewidth=1)
ax.axvline(covid_end,   color="orange", linestyle="--", linewidth=1)

peak_row = nat_trend.loc[nat_trend[unemp_col].idxmax()]
ax.annotate(f"Peak: {peak_row[unemp_col]:.1f}%",
            xy=(peak_row["Date_dt"], peak_row[unemp_col]),
            xytext=(10, 12), textcoords="offset points",
            arrowprops=dict(arrowstyle="->", color="black"), fontsize=9)

ax.set_title("India — Monthly Unemployment Rate Trend (with Covid-19 Period)",
             fontsize=13, fontweight="bold")
ax.set_xlabel("Date", fontsize=11)
ax.set_ylabel("Unemployment Rate (%)", fontsize=11)
ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.1f%%"))
ax.legend(fontsize=9)
ax.grid(True, linestyle="--", alpha=0.4)
plt.tight_layout()
plt.savefig(os.path.join(BASE, "unemployment_national_trend.png"), dpi=120)
print("\nSaved: unemployment_national_trend.png")
plt.close()

# ─────────────────────────────────────────────
# 5. FIGURE 2 — State-wise Average Unemployment (bar)
# ─────────────────────────────────────────────
state_avg = (
    df_india.groupby("Region")[unemp_col]
    .mean()
    .sort_values(ascending=False)
)

fig, ax = plt.subplots(figsize=(14, 6))
palette = plt.cm.RdYlGn_r(np.linspace(0, 1, len(state_avg)))
bars = ax.bar(state_avg.index, state_avg.values, color=palette, edgecolor="white", linewidth=0.5)
ax.set_title("State-wise Average Unemployment Rate", fontsize=13, fontweight="bold")
ax.set_xlabel("State / Region", fontsize=11)
ax.set_ylabel("Avg Unemployment Rate (%)", fontsize=11)
ax.set_xticks(range(len(state_avg)))
ax.set_xticklabels(state_avg.index, rotation=55, ha="right", fontsize=8)
ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.1f%%"))
ax.grid(axis="y", linestyle="--", alpha=0.4)
for bar in bars:
    h = bar.get_height()
    ax.text(bar.get_x() + bar.get_width() / 2, h + 0.2,
            f"{h:.1f}", ha="center", fontsize=7)
plt.tight_layout()
plt.savefig(os.path.join(BASE, "unemployment_statewise.png"), dpi=120)
print("Saved: unemployment_statewise.png")
plt.close()

# ─────────────────────────────────────────────
# 6. FIGURE 3 — Rural vs Urban Unemployment
# ─────────────────────────────────────────────
if "Area" in df_india.columns:
    area_monthly = (
        df_india.groupby(["Month", "Area"])[unemp_col]
        .mean()
        .unstack("Area")
        .reset_index()
        .sort_values("Month")
    )
    area_monthly["Date_dt"] = area_monthly["Month"].dt.to_timestamp()

    fig, ax = plt.subplots(figsize=(12, 5))
    for area, color in zip(["Rural", "Urban"], ["#2ca02c", "#1f77b4"]):
        if area in area_monthly.columns:
            ax.plot(area_monthly["Date_dt"], area_monthly[area],
                    label=area, color=color, linewidth=2, marker="o", markersize=4)

    ax.axvspan(covid_start, covid_end, alpha=0.12, color="orange", label="Covid-19 Period")
    ax.set_title("Rural vs Urban Unemployment Rate Over Time", fontsize=13, fontweight="bold")
    ax.set_xlabel("Date", fontsize=11)
    ax.set_ylabel("Unemployment Rate (%)", fontsize=11)
    ax.legend(fontsize=10)
    ax.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(os.path.join(BASE, "unemployment_rural_vs_urban.png"), dpi=120)
    print("Saved: unemployment_rural_vs_urban.png")
    plt.close()

# ─────────────────────────────────────────────
# 7. FIGURE 4 — Pre-Covid vs During-Covid Box Plot
# ─────────────────────────────────────────────
df_india["Period"] = df_india["Date"].apply(
    lambda d: "During Covid" if pd.Timestamp("2020-03-01") <= d <= pd.Timestamp("2020-12-31")
    else ("Pre-Covid" if d < pd.Timestamp("2020-03-01") else "Post-Covid (partial)")
)
period_data = [grp[unemp_col].dropna().values for _, grp in df_india.groupby("Period")]
period_labels = list(df_india.groupby("Period").groups.keys())

fig, ax = plt.subplots(figsize=(8, 5))
bp = ax.boxplot(period_data, labels=period_labels, patch_artist=True,
                medianprops=dict(color="black", linewidth=2))
colors_box = ["#4e79a7", "#e15759", "#59a14f"]
for patch, color in zip(bp["boxes"], colors_box[:len(bp["boxes"])]):
    patch.set_facecolor(color)
    patch.set_alpha(0.7)
ax.set_title("Unemployment Rate: Pre-Covid vs During Covid", fontsize=12, fontweight="bold")
ax.set_ylabel("Unemployment Rate (%)", fontsize=11)
ax.grid(axis="y", linestyle="--", alpha=0.4)
plt.tight_layout()
plt.savefig(os.path.join(BASE, "unemployment_covid_boxplot.png"), dpi=120)
print("Saved: unemployment_covid_boxplot.png")
plt.close()

# ─────────────────────────────────────────────
# 8. Key Insights
# ─────────────────────────────────────────────
pre   = df_india[df_india["Period"] == "Pre-Covid"][unemp_col]
covid = df_india[df_india["Period"] == "During Covid"][unemp_col]

print("\n" + "=" * 60)
print("KEY INSIGHTS")
print("=" * 60)
print(f"  Pre-Covid  avg unemployment  : {pre.mean():.2f}%")
print(f"  During-Covid avg unemployment: {covid.mean():.2f}%")
print(f"  Increase during Covid        : {covid.mean() - pre.mean():.2f}%")
peak = df_india.loc[df_india[unemp_col].idxmax()]
print(f"  Peak unemployment            : {peak[unemp_col]:.2f}% in {peak['Region']} on {peak['Date'].date()}")
top5 = state_avg.head(5)
print(f"\n  Top 5 highest-unemployment states:")
for state, val in top5.items():
    print(f"    {state:<30} {val:.2f}%")

print("\n[TASK 2 COMPLETE] All results saved in:", BASE)
