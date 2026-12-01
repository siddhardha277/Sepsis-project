from scipy.stats import ks_2samp

def detect_drift(X_train, X_test):
    drift_features = 0

    for col in X_train.columns:
        p_value = ks_2samp(X_train[col], X_test[col]).pvalue
        if p_value < 0.05:
            drift_features += 1

    return drift_features   