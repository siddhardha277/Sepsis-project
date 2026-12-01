from sklearn.metrics import roc_curve, auc, precision_recall_curve
import matplotlib.pyplot as plt

def evaluate_model(xgb, iso, X_test, y_test):

    # 🔥 IMPORTANT: use y_score (not y_pred)
    y_pred, y_score = hybrid_prediction(xgb, iso, X_test)

    # =========================
    # ROC CURVE
    # =========================
    fpr, tpr, _ = roc_curve(y_test, y_score)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(6,5))
    plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.2f}", color='blue')
    plt.plot([0,1], [0,1], linestyle='--', color='gray')
    plt.title("ROC Curve")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend()
    plt.grid()
    plt.show()

    # =========================
    # PRECISION-RECALL CURVE ✅ FIXED
    # =========================
    precision, recall, _ = precision_recall_curve(y_test, y_score)

    plt.figure(figsize=(6,5))
    plt.plot(recall, precision, color='green')
    plt.title("Precision-Recall Curve")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.grid()
    plt.show()

    # =========================
    # DISTRIBUTION GRAPH
    # =========================
    normal = y_score[y_test == 0]
    sepsis = y_score[y_test == 1]

    plt.figure(figsize=(6,5))
    plt.hist(normal, bins=30, alpha=0.6, label="Normal", color='blue')
    plt.hist(sepsis, bins=30, alpha=0.6, label="Sepsis", color='red')
    plt.title("Risk Score Distribution")
    plt.xlabel("Risk Score")
    plt.ylabel("Count")
    plt.legend()
    plt.show()

    print(f"\nAUC Score: {roc_auc:.3f}")