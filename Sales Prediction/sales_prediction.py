"""
TASK 4: Sales Prediction using Python
CodeAlpha Data Science Internship
-----------------------------------
Dataset   : Advertising.csv
Columns   : TV, Radio, Newspaper (ad spend), Sales (target)
Libraries : pandas, scikit-learn, matplotlib (lightweight — no heavy deps)
Goal      : Predict future sales based on advertising spend across channels,
            analyze how changes in advertising impact sales outcomes, and
            deliver actionable marketing insights.
"""

import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

BASE = os.path.dirname(os.path.abspath(__file__))
df = pd.read_csv(os.path.join(BASE, "Advertising.csv"), index_col=0)

print("=" * 60)
print("TASK 4 — Sales Prediction using Python")
print("=" * 60)
print(f"\nShape   : {df.shape}")
print(f"Columns : {list(df.columns)}")
print(f"\nMissing values:\n{df.isnull().sum()}")
print(f"\nStatistical summary:\n{df.describe().round(2)}")

# ─────────────────────────────────────────────
# 1. EDA — Correlation
# ─────────────────────────────────────────────
features = ["TV", "Radio", "Newspaper"]
target   = "Sales"

corr = df[features + [target]].corr()
print(f"\nCorrelation with Sales:\n{corr[target].drop(target).round(4)}")

# ─────────────────────────────────────────────
# 2. Feature Engineering — Interaction Terms
# ─────────────────────────────────────────────
df["TV_Radio"]       = df["TV"] * df["Radio"]
df["TV_Newspaper"]   = df["TV"] * df["Newspaper"]
df["Radio_Newspaper"]= df["Radio"] * df["Newspaper"]
df["Total_Spend"]    = df["TV"] + df["Radio"] + df["Newspaper"]
df["TV_share"]       = df["TV"] / (df["Total_Spend"] + 1)
df["Radio_share"]    = df["Radio"] / (df["Total_Spend"] + 1)

ext_features = features + ["TV_Radio", "TV_Newspaper", "Radio_Newspaper",
                            "Total_Spend", "TV_share", "Radio_share"]
X = df[ext_features]
y = df[target]

# ─────────────────────────────────────────────
# 3. Train-Test Split & Scaling
# ─────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
scaler    = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

# ─────────────────────────────────────────────
# 4. Models
# ─────────────────────────────────────────────
models = {
    "Linear Regression"   : LinearRegression(),
    "Ridge Regression"    : Ridge(alpha=1.0),
    "Lasso Regression"    : Lasso(alpha=0.1),
    "Decision Tree"       : DecisionTreeRegressor(max_depth=5, random_state=42),
    "Random Forest"       : RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
}

results = {}
print("\n--- Model Comparison ---")
header = f"{'Model':<25} {'MAE':>7} {'RMSE':>7} {'R²':>8}"
print(header)
print("-" * len(header))

for name, model in models.items():
    model.fit(X_train_s, y_train)
    y_pred = model.predict(X_test_s)
    mae  = mean_absolute_error(y_test, y_pred)
    rmse = mean_squared_error(y_test, y_pred) ** 0.5
    r2   = r2_score(y_test, y_pred)
    results[name] = {"mae": mae, "rmse": rmse, "r2": r2, "model": model, "y_pred": y_pred}
    print(f"{name:<25} {mae:>7.3f} {rmse:>7.3f} {r2:>8.4f}")

best_name = max(results, key=lambda n: results[n]["r2"])
best = results[best_name]
print(f"\nBest Model : {best_name}  |  R² = {best['r2']:.4f}  |  RMSE = {best['rmse']:.3f}")

# ─────────────────────────────────────────────
# 5. Visualisations
# ─────────────────────────────────────────────

# --- 5a. Scatter: Ad Spend vs Sales (per channel) ---
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
colors = {"TV": "#4e79a7", "Radio": "#f28e2b", "Newspaper": "#e15759"}
for ax, channel in zip(axes, ["TV", "Radio", "Newspaper"]):
    ax.scatter(df[channel], df["Sales"], alpha=0.6, color=colors[channel],
               edgecolors="white", linewidth=0.4, s=50)
    # Fit a simple regression line
    m, b = np.polyfit(df[channel], df["Sales"], 1)
    x_line = np.linspace(df[channel].min(), df[channel].max(), 100)
    ax.plot(x_line, m * x_line + b, color="black", linewidth=1.5, linestyle="--")
    ax.set_xlabel(f"{channel} Ad Spend ($000s)", fontsize=10)
    ax.set_ylabel("Sales", fontsize=10)
    ax.set_title(f"{channel} vs Sales\n(r = {df[channel].corr(df['Sales']):.3f})", fontsize=10)
    ax.grid(True, linestyle="--", alpha=0.4)
plt.suptitle("Advertising Spend vs Sales — Channel Analysis", fontsize=13, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(BASE, "sales_adspend_vs_sales.png"), dpi=120, bbox_inches="tight")
print("\nSaved: sales_adspend_vs_sales.png")
plt.close()

# --- 5b. Correlation Heatmap (manual) ---
corr_matrix = df[["TV", "Radio", "Newspaper", "Sales"]].corr().round(3)
fig, ax = plt.subplots(figsize=(6, 5))
data = corr_matrix.values
labels = corr_matrix.columns.tolist()
im = ax.imshow(data, cmap="coolwarm", vmin=-1, vmax=1, aspect="auto")
plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
ax.set_xticks(range(len(labels)))
ax.set_yticks(range(len(labels)))
ax.set_xticklabels(labels, fontsize=10)
ax.set_yticklabels(labels, fontsize=10)
for i in range(len(labels)):
    for j in range(len(labels)):
        ax.text(j, i, f"{data[i, j]:.2f}", ha="center", va="center",
                fontsize=10, color="white" if abs(data[i, j]) > 0.6 else "black")
ax.set_title("Correlation Heatmap", fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(BASE, "sales_correlation_heatmap.png"), dpi=120)
print("Saved: sales_correlation_heatmap.png")
plt.close()

# --- 5c. Actual vs Predicted ---
y_pred_best = best["y_pred"]
fig, ax = plt.subplots(figsize=(6, 6))
ax.scatter(y_test, y_pred_best, alpha=0.7, color="#4e79a7", edgecolors="white", linewidth=0.4, s=70)
lim = max(y_test.max(), y_pred_best.max()) + 1
ax.plot([0, lim], [0, lim], "r--", linewidth=1.5, label="Perfect Prediction")
ax.set_xlabel("Actual Sales", fontsize=11)
ax.set_ylabel("Predicted Sales", fontsize=11)
ax.set_title(f"Actual vs Predicted — {best_name}", fontsize=12, fontweight="bold")
ax.text(0.05, 0.88, f"R² = {best['r2']:.4f}\nMAE = {best['mae']:.3f}",
        transform=ax.transAxes, fontsize=10,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", edgecolor="gray"))
ax.legend(fontsize=9)
ax.grid(True, linestyle="--", alpha=0.4)
plt.tight_layout()
plt.savefig(os.path.join(BASE, "sales_actual_vs_predicted.png"), dpi=120)
print("Saved: sales_actual_vs_predicted.png")
plt.close()

# --- 5d. Feature Importance (Random Forest) ---
rf_model  = results["Random Forest"]["model"]
feat_imp  = pd.Series(rf_model.feature_importances_, index=ext_features).sort_values(ascending=True)

fig, ax = plt.subplots(figsize=(8, 5))
palette = plt.cm.plasma(np.linspace(0.2, 0.9, len(feat_imp)))
feat_imp.plot(kind="barh", ax=ax, color=palette, edgecolor="white")
ax.set_title("Feature Importance — Random Forest", fontsize=12, fontweight="bold")
ax.set_xlabel("Importance Score", fontsize=11)
ax.grid(axis="x", linestyle="--", alpha=0.4)
plt.tight_layout()
plt.savefig(os.path.join(BASE, "sales_feature_importance.png"), dpi=120)
print("Saved: sales_feature_importance.png")
plt.close()

# ─────────────────────────────────────────────
# 6. Actionable Business Insights
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("ACTIONABLE MARKETING INSIGHTS")
print("=" * 60)
tv_corr    = df["TV"].corr(df["Sales"])
radio_corr = df["Radio"].corr(df["Sales"])
news_corr  = df["Newspaper"].corr(df["Sales"])

print(f"  TV correlation with Sales       : {tv_corr:.3f} (strongest driver)")
print(f"  Radio correlation with Sales    : {radio_corr:.3f} (moderate impact)")
print(f"  Newspaper correlation with Sales: {news_corr:.3f} (weakest impact)")
print(f"\n  Recommendation:")
print(f"    → Prioritise TV advertising for maximum sales impact.")
print(f"    → Radio provides good ROI as a secondary channel.")
print(f"    → Newspaper spend has diminishing returns; reduce allocation.")
print(f"\n  Model Performance (Best: {best_name}):")
print(f"    R²   = {best['r2']:.4f}  → explains {best['r2']*100:.1f}% of sales variance")
print(f"    MAE  = {best['mae']:.3f}  → avg prediction error ±{best['mae']:.2f} units")
print(f"    RMSE = {best['rmse']:.3f}")

# Sample prediction
sample_input = pd.DataFrame([{
    "TV": 150, "Radio": 30, "Newspaper": 20,
    "TV_Radio": 150 * 30, "TV_Newspaper": 150 * 20, "Radio_Newspaper": 30 * 20,
    "Total_Spend": 200, "TV_share": 150 / 201, "Radio_share": 30 / 201
}])
sample_s  = scaler.transform(sample_input)
pred_sales = best["model"].predict(sample_s)[0]
print(f"\n  Sample Forecast (TV=$150k, Radio=$30k, Newspaper=$20k):")
print(f"    Predicted Sales → {pred_sales:.2f} units")

print("\n[TASK 4 COMPLETE] All results saved in:", BASE)
