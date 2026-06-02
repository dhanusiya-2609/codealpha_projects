"""
TASK 3: Car Price Prediction with Machine Learning
CodeAlpha Data Science Internship
-----------------------------------
Dataset   : car data.csv
Libraries : pandas, scikit-learn, matplotlib (lightweight — no heavy deps)
Goal      : Predict the selling price of a car using regression models.
            Cover preprocessing, feature engineering, and evaluation.
"""

import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

BASE = os.path.dirname(os.path.abspath(__file__))
df = pd.read_csv(os.path.join(BASE, "car data.csv"))

print("=" * 60)
print("TASK 3 — Car Price Prediction with Machine Learning")
print("=" * 60)
print(f"\nShape   : {df.shape}")
print(f"Columns : {list(df.columns)}")
print(f"\nMissing values:\n{df.isnull().sum()}")
print(f"\nStatistical summary:\n{df.describe().round(2)}")

# ─────────────────────────────────────────────
# 1. Feature Engineering
# ─────────────────────────────────────────────
current_year = 2024
df["Car_Age"]       = current_year - df["Year"]
df["Price_Diff"]    = df["Present_Price"] - df["Selling_Price"]   # not used in model (target leakage check)
df["Kms_per_Year"]  = df["Driven_kms"] / (df["Car_Age"] + 1)

print(f"\nNew features created: Car_Age, Kms_per_Year")

# ─────────────────────────────────────────────
# 2. Encode Categorical Variables
# ─────────────────────────────────────────────
cat_cols = ["Fuel_Type", "Selling_type", "Transmission"]
le = LabelEncoder()
for col in cat_cols:
    df[col + "_Enc"] = le.fit_transform(df[col])

features = [
    "Present_Price", "Car_Age", "Driven_kms", "Kms_per_Year",
    "Fuel_Type_Enc", "Selling_type_Enc", "Transmission_Enc", "Owner"
]
X = df[features]
y = df["Selling_Price"]

print(f"\nFeatures used: {features}")
print(f"Target       : Selling_Price")

# ─────────────────────────────────────────────
# 3. Train-Test Split & Scaling
# ─────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
scaler  = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

# ─────────────────────────────────────────────
# 4. Train & Evaluate Models
# ─────────────────────────────────────────────
models = {
    "Linear Regression"   : LinearRegression(),
    "Ridge Regression"    : Ridge(alpha=1.0),
    "Decision Tree"       : DecisionTreeRegressor(max_depth=6, random_state=42),
    "Random Forest"       : RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
    "Gradient Boosting"   : GradientBoostingRegressor(n_estimators=100, max_depth=4, random_state=42),
}

results = {}
print("\n--- Model Comparison ---")
header = f"{'Model':<25} {'MAE':>8} {'RMSE':>8} {'R²':>8}"
print(header)
print("-" * len(header))

for name, model in models.items():
    model.fit(X_train_s, y_train)
    y_pred = model.predict(X_test_s)
    mae  = mean_absolute_error(y_test, y_pred)
    rmse = mean_squared_error(y_test, y_pred) ** 0.5
    r2   = r2_score(y_test, y_pred)
    results[name] = {"mae": mae, "rmse": rmse, "r2": r2, "model": model, "y_pred": y_pred}
    print(f"{name:<25} {mae:>8.2f} {rmse:>8.2f} {r2:>8.4f}")

best_name = max(results, key=lambda n: results[n]["r2"])
best = results[best_name]
print(f"\nBest Model : {best_name}  |  R² = {best['r2']:.4f}")

# ─────────────────────────────────────────────
# 5. Visualisations
# ─────────────────────────────────────────────

# --- 5a. Feature Importance (Random Forest) ---
rf_model = results["Random Forest"]["model"]
feat_imp = pd.Series(rf_model.feature_importances_, index=features).sort_values(ascending=True)

fig, ax = plt.subplots(figsize=(8, 5))
colors = plt.cm.viridis(np.linspace(0.2, 0.9, len(feat_imp)))
feat_imp.plot(kind="barh", ax=ax, color=colors, edgecolor="white")
ax.set_title("Feature Importance — Random Forest", fontsize=12, fontweight="bold")
ax.set_xlabel("Importance Score", fontsize=11)
ax.grid(axis="x", linestyle="--", alpha=0.4)
plt.tight_layout()
plt.savefig(os.path.join(BASE, "carprice_feature_importance.png"), dpi=120)
print("\nSaved: carprice_feature_importance.png")
plt.close()

# --- 5b. Actual vs Predicted (Best Model) ---
fig, ax = plt.subplots(figsize=(7, 6))
y_pred_best = best["y_pred"]
ax.scatter(y_test, y_pred_best, alpha=0.65, color="#4e79a7", edgecolors="white", linewidth=0.4, s=60)
lim = max(y_test.max(), y_pred_best.max()) * 1.05
ax.plot([0, lim], [0, lim], "r--", linewidth=1.5, label="Perfect Prediction")
ax.set_xlabel("Actual Selling Price (Lakhs)", fontsize=11)
ax.set_ylabel("Predicted Selling Price (Lakhs)", fontsize=11)
ax.set_title(f"Actual vs Predicted — {best_name}", fontsize=12, fontweight="bold")
ax.legend(fontsize=9)
ax.grid(True, linestyle="--", alpha=0.4)
# Annotate R²
ax.text(0.05, 0.92, f"R² = {best['r2']:.4f}\nMAE = {best['mae']:.2f}",
        transform=ax.transAxes, fontsize=10,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", edgecolor="gray"))
plt.tight_layout()
plt.savefig(os.path.join(BASE, "carprice_actual_vs_predicted.png"), dpi=120)
print("Saved: carprice_actual_vs_predicted.png")
plt.close()

# --- 5c. R² Comparison Bar ---
fig, ax = plt.subplots(figsize=(8, 4))
names  = list(results.keys())
r2vals = [results[n]["r2"] for n in names]
palette = ["#4e79a7", "#76b7b2", "#f28e2b", "#59a14f", "#e15759"]
bars = ax.bar(names, r2vals, color=palette, edgecolor="white")
ax.set_ylabel("R² Score", fontsize=11)
ax.set_title("Model R² Comparison", fontsize=12, fontweight="bold")
ax.set_xticks(range(len(names)))
ax.set_xticklabels(names, rotation=25, ha="right", fontsize=9)
ax.set_ylim(0, 1.05)
for bar, val in zip(bars, r2vals):
    ax.text(bar.get_x() + bar.get_width() / 2, val + 0.01,
            f"{val:.3f}", ha="center", fontsize=9)
ax.grid(axis="y", linestyle="--", alpha=0.4)
plt.tight_layout()
plt.savefig(os.path.join(BASE, "carprice_r2_comparison.png"), dpi=120)
print("Saved: carprice_r2_comparison.png")
plt.close()

# --- 5d. Residual Plot ---
residuals = y_test.values - y_pred_best
fig, ax = plt.subplots(figsize=(8, 4))
ax.scatter(y_pred_best, residuals, alpha=0.6, color="#9467bd", edgecolors="white", linewidth=0.3, s=50)
ax.axhline(0, color="red", linewidth=1.5, linestyle="--")
ax.set_xlabel("Predicted Price", fontsize=11)
ax.set_ylabel("Residual (Actual − Predicted)", fontsize=11)
ax.set_title(f"Residual Plot — {best_name}", fontsize=12, fontweight="bold")
ax.grid(True, linestyle="--", alpha=0.4)
plt.tight_layout()
plt.savefig(os.path.join(BASE, "carprice_residuals.png"), dpi=120)
print("Saved: carprice_residuals.png")
plt.close()

# ─────────────────────────────────────────────
# 6. Sample Prediction
# ─────────────────────────────────────────────
sample = pd.DataFrame([{
    "Present_Price": 8.5, "Car_Age": 5, "Driven_kms": 40000,
    "Kms_per_Year": 40000 / 6, "Fuel_Type_Enc": 1,
    "Selling_type_Enc": 0, "Transmission_Enc": 0, "Owner": 0
}])
sample_s = scaler.transform(sample)
pred_price = best["model"].predict(sample_s)[0]
print(f"\nSample Prediction (Present=8.5L, Age=5yr, 40k km, Diesel, Dealer, Manual):")
print(f"  Estimated Selling Price : ₹ {pred_price:.2f} Lakhs")

print("\n[TASK 3 COMPLETE] All results saved in:", BASE)
