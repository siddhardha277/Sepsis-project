from xgboost import XGBClassifier
from sklearn.ensemble import IsolationForest
import numpy as np

def train_xgboost(X_train, y_train, X_val=None, y_val=None):
    scale = (y_train == 0).sum() / max((y_train == 1).sum(), 1)

    model = XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=3,
        gamma=1,
        reg_alpha=0.5,
        reg_lambda=2.0,
        scale_pos_weight=scale,
        eval_metric='logloss',
        random_state=42
    )

    if X_val is not None and y_val is not None:
        model.fit(
            X_train, y_train,
            eval_set=[(X_train, y_train), (X_val, y_val)],
            verbose=False
        )
    else:
        model.fit(X_train, y_train)

    return model


def train_isolation_forest(X_train, y_train):
    normal_data = X_train[y_train == 0]

    iso = IsolationForest(
        contamination=0.03,
        n_estimators=200,
        max_samples='auto',
        random_state=42
    )

    iso.fit(normal_data)
    return iso


def hybrid_prediction(xgb, iso, X_test):
    y_prob = xgb.predict_proba(X_test)[:, 1]
    anomaly_scores = -iso.decision_function(X_test)

    anomaly_scaled = (anomaly_scores - anomaly_scores.min()) / (
        anomaly_scores.max() - anomaly_scores.min() + 1e-6
    )

    hybrid_score = (0.85 * y_prob) + (0.15 * anomaly_scaled)
    hybrid_pred = (hybrid_score > 0.1).astype(int)

    return hybrid_pred, hybrid_score