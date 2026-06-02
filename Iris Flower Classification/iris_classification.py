"""
TASK 1: Iris Flower Classification
CodeAlpha Data Science Internship
-----------------------------------
Dataset   : Iris.csv
Libraries : pandas, scikit-learn, matplotlib (lightweight — no heavy deps)
Goal      : Train a classification model to identify Iris species based on
            sepal/petal measurements and evaluate its performance.
"""

import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # headless backend (no display required)
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, ConfusionMatrixDisplay,
)

# ─────────────────────────────────────────────
# 1. Load & Inspect Data
# ─────────────────────────────────────────────
BASE = os.path.dirname(os.path.abspath(__file__))
df = pd.read_csv(os.path.join(BASE, "Iris.csv"))

print("=" * 55)
print("TASK 1 — Iris Flower Classification")
print("=" * 55)
print(f"\nShape        : {df.shape}")
print(f"Columns      : {list(df.columns)}")
print(f"\nClass distribution:\n{df['Species'].value_counts()}")
print(f"\nMissing values:\n{df.isnull().sum()}")
print(f"\nStatistical summary:\n{df.describe().round(2)}")

# ─────────────────────────────────────────────
# 2. Preprocessing
# ─────────────────────────────────────────────
# Drop the Id column (not a feature)
df.drop(columns=["Id"], inplace=True, errors="ignore")

features = ["SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm"]
X = df[features].values
y = df["Species"].values

le = LabelEncoder()
y_enc = le.fit_transform(y)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_enc, test_size=0.2, random_state=42, stratify=y_enc
)

# ─────────────────────────────────────────────
# 3. Train & Evaluate Multiple Models
# ─────────────────────────────────────────────
models = {
    "K-Nearest Neighbors (k=5)": KNeighborsClassifier(n_neighbors=5),
    "Decision Tree          ": DecisionTreeClassifier(max_depth=4, random_state=42),
    "Gaussian Naive Bayes   ": GaussianNB(),
}

results = {}
print("\n--- Model Comparison ---")
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    cv_scores = cross_val_score(model, X_scaled, y_enc, cv=5)
    results[name] = {"acc": acc, "cv_mean": cv_scores.mean(), "model": model}
    print(f"{name}  Test Acc: {acc:.4f}  |  CV Mean: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

# Best model
best_name = max(results, key=lambda n: results[n]["acc"])
best = results[best_name]
best_model = best["model"]
y_pred_best = best_model.predict(X_test)

print(f"\nBest Model : {best_name.strip()}")
print(f"Accuracy   : {best['acc']:.4f}\n")
print("Classification Report:")
print(classification_report(y_test, y_pred_best, target_names=le.classes_))

# ─────────────────────────────────────────────
# 4. Visualisations
# ─────────────────────────────────────────────
colors = {"Iris-setosa": "#4e79a7", "Iris-versicolor": "#f28e2b", "Iris-virginica": "#59a14f"}
fig, axes = plt.subplots(2, 2, figsize=(12, 9))
fig.suptitle("Iris Flower Classification – EDA", fontsize=15, fontweight="bold", y=1.01)

pairs = [
    ("SepalLengthCm", "SepalWidthCm"),
    ("PetalLengthCm", "PetalWidthCm"),
    ("SepalLengthCm", "PetalLengthCm"),
    ("SepalWidthCm",  "PetalWidthCm"),
]
for ax, (xcol, ycol) in zip(axes.flat, pairs):
    for species, grp in df.groupby("Species"):
        ax.scatter(grp[xcol], grp[ycol], label=species,
                   color=colors[species], alpha=0.75, edgecolors="white", linewidth=0.4, s=50)
    ax.set_xlabel(xcol, fontsize=9)
    ax.set_ylabel(ycol, fontsize=9)
    ax.set_title(f"{xcol} vs {ycol}", fontsize=10)
    ax.legend(fontsize=7)
    ax.grid(True, linestyle="--", alpha=0.4)

plt.tight_layout()
plt.savefig(os.path.join(BASE, "iris_scatter_plots.png"), dpi=120, bbox_inches="tight")
print("Saved: iris_scatter_plots.png")
plt.close()

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred_best)
fig, ax = plt.subplots(figsize=(6, 5))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=le.classes_)
disp.plot(ax=ax, colorbar=False, cmap="Blues")
ax.set_title(f"Confusion Matrix — {best_name.strip()}", fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(BASE, "iris_confusion_matrix.png"), dpi=120)
print("Saved: iris_confusion_matrix.png")
plt.close()

# Model Accuracy Comparison Bar
fig, ax = plt.subplots(figsize=(7, 4))
names = [n.strip() for n in results]
accs  = [results[n]["acc"] for n in results]
bars  = ax.barh(names, accs, color=["#4e79a7", "#f28e2b", "#59a14f"], edgecolor="white")
ax.set_xlim(0.8, 1.01)
ax.set_xlabel("Test Accuracy", fontsize=11)
ax.set_title("Model Accuracy Comparison", fontsize=12, fontweight="bold")
for bar, val in zip(bars, accs):
    ax.text(val + 0.001, bar.get_y() + bar.get_height() / 2,
            f"{val:.4f}", va="center", fontsize=10)
ax.grid(axis="x", linestyle="--", alpha=0.5)
plt.tight_layout()
plt.savefig(os.path.join(BASE, "iris_model_comparison.png"), dpi=120)
print("Saved: iris_model_comparison.png")
plt.close()

print("\n[TASK 1 COMPLETE] All results saved in:", BASE)
