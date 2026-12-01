import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    roc_auc_score, confusion_matrix, roc_curve,
    precision_recall_curve, average_precision_score
)

from preprocessing import load_data
from feature_engineering import create_features
from model import train_xgboost, train_isolation_forest, hybrid_prediction

def create_early_label(df, horizon=6):
    df = df.copy()
    df["EarlyLabel"] = 0
    sepsis_indices = df[df["SepsisLabel"] == 1].index
    for i in sepsis_indices:
        start_idx = max(0, i - horizon)
        df.loc[start_idx:i, "EarlyLabel"] = 1
    return df

# Load and prepare data
df = load_data("../Dataset.csv")
vital_cols = ["HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp", "SepsisLabel"]
df = df[vital_cols].copy()
df = create_early_label(df, horizon=6)
df = create_features(df)

X = df.drop(["SepsisLabel", "EarlyLabel"], axis=1)
y = df["EarlyLabel"]

X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.30, stratify=y, random_state=999)

# Add noise for robustness
np.random.seed(999)
noise_cols = ["HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp"]
for col in noise_cols:
    if col in X_train.columns:
        noise = np.random.normal(0, 0.03, len(X_train))
        X_train.loc[:, col] = X_train[col] * (1 + noise)
    if col in X_val.columns:
        noise = np.random.normal(0, 0.03, len(X_val))
        X_val.loc[:, col] = X_val[col] * (1 + noise)

# Train models
xgb = train_xgboost(X_train, y_train, X_val, y_val)
iso = train_isolation_forest(X_train, y_train)

# Threshold tuning on validation set
_, y_score_val = hybrid_prediction(xgb, iso, X_val)
thresholds = np.arange(0.35, 0.75, 0.03)
best_f1 = 0
best_thresh = 0.5
for t in thresholds:
    y_pred_t = (y_score_val > t).astype(int)
    f1_t = f1_score(y_val, y_pred_t, zero_division=0)
    if f1_t > best_f1:
        best_f1 = f1_t
        best_thresh = t

print(f"\nBest Threshold (based on F1-score): {best_thresh:.3f}")

# Final predictions on training set
_, y_score_train = hybrid_prediction(xgb, iso, X_train)
y_pred_train_final = (y_score_train > best_thresh).astype(int)

# Calculate all metrics
train_acc = accuracy_score(y_train, y_pred_train_final)
train_precision = precision_score(y_train, y_pred_train_final, zero_division=0)
train_recall = recall_score(y_train, y_pred_train_final, zero_division=0)
train_f1 = f1_score(y_train, y_pred_train_final, zero_division=0)
train_auroc = roc_auc_score(y_train, y_score_train)
train_auprc = average_precision_score(y_train, y_score_train)

# === PRINT METRICS IN OUTPUT ===
print("\n" + "="*50)
print("MODEL PERFORMANCE METRICS ")
print("="*50)
print(f"Accuracy     : {train_acc:.4f}  ({train_acc*100:.2f}%)")
print(f"Precision    : {train_precision:.4f}")
print(f"Recall       : {train_recall:.4f}")
print(f"F1 Score     : {train_f1:.4f}")
print(f"AUROC        : {train_auroc:.4f}")
print(f"AUPRC        : {train_auprc:.4f}")
print("="*50)

# === PLOTS (your existing plots remain the same) ===
# 1. Confusion Matrix
cm = confusion_matrix(y_train, y_pred_train_final)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues_r",
            xticklabels=["Normal", "Sepsis"], 
            yticklabels=["Normal", "Sepsis"],
            cbar_kws={"label": "Count", "shrink": 0.8})
plt.title("Confusion Matrix", fontsize=18, fontweight="bold", pad=20)
plt.xlabel("Predicted", fontsize=14, fontweight="bold")
plt.ylabel("Actual", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("01_confusion_matrix.png", dpi=300, bbox_inches="tight", facecolor="white")
plt.close()

# 2. ROC Curve
fpr, tpr, _ = roc_curve(y_train, y_score_train)
plt.figure(figsize=(10, 8))
plt.plot(fpr, tpr, color="darkorange", linewidth=4, label=f"AUROC = {train_auroc:.3f}")
plt.plot([0, 1], [0, 1], "--", color="navy", alpha=0.7, linewidth=2)
plt.xlabel("False Positive Rate", fontsize=14, fontweight="bold")
plt.ylabel("True Positive Rate", fontsize=14, fontweight="bold")
plt.title("ROC Curve", fontsize=18, fontweight="bold", pad=20)
plt.legend(fontsize=12, frameon=True)
plt.grid(alpha=0.3)
plt.gca().set_aspect('equal')
plt.tight_layout()
plt.savefig("02_roc_curve.png", dpi=300, bbox_inches="tight", facecolor="white")
plt.close()

# 3. Precision-Recall Curve
prec, rec, _ = precision_recall_curve(y_train, y_score_train)
plt.figure(figsize=(10, 8))
plt.plot(rec, prec, color="purple", linewidth=4, label=f"AUPRC = {train_auprc:.3f}")
plt.xlabel("Recall", fontsize=14, fontweight="bold")
plt.ylabel("Precision", fontsize=14, fontweight="bold")
plt.title("Precision-Recall Curve", fontsize=18, fontweight="bold", pad=20)
plt.legend(fontsize=12, frameon=True)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("03_precision_recall.png", dpi=300, bbox_inches="tight", facecolor="white")
plt.close()

# 4. Performance Metrics Bar Chart
metric_names = ["Accuracy", "Precision", "Recall", "F1"]
metric_vals = [train_acc, train_precision, train_recall, train_f1]
colors = ["#2E86AB", "#A23B72", "#F18F01", "#C73E1D"]

plt.figure(figsize=(10, 8))
bars = plt.bar(metric_names, metric_vals, color=colors, alpha=0.85, edgecolor="white", linewidth=2)
plt.title("Performance Metrics", fontsize=18, fontweight="bold", pad=20)
plt.ylabel("Score", fontsize=14, fontweight="bold")
plt.ylim(0, 1.05)
for bar, val in zip(bars, metric_vals):
    plt.text(bar.get_x() + bar.get_width()/2, val + 0.015, f"{val:.3f}",
             ha="center", va="bottom", fontweight="bold", fontsize=12)
plt.tight_layout()
plt.savefig("04_performance_metrics.png", dpi=300, bbox_inches="tight", facecolor="white")
plt.close()
