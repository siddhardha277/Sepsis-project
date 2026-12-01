import pandas as pd
import numpy as np
from preprocessing import load_data, create_early_label
from feature_engineering import create_features
from model import train_xgboost, train_isolation_forest
import model_store

def safe_clean_data(df):
    """Gentle cleaning - preserves vital signs ONLY removes bad rows"""
    print("Gentle cleaning (preserving vital signs)...")
    initial_rows = len(df)
    
    # Keep rows with at least 50% data
    df = df.dropna(thresh=len(df.columns)//2)
    
    # Mild outlier filtering
    for col in ['HR','O2Sat','Temp','SBP','MAP','DBP','Resp']:
        if col in df.columns:
            lower, upper = df[col].quantile([0.01, 0.99])
            df = df[(df[col] >= lower) & (df[col] <= upper)]
    
    print(f"Rows: {initial_rows:,} -> {len(df):,} ({initial_rows-len(df):,} removed)")
    return df

def train_model():
    print("Training sepsis prediction model...")
    
    # Step 1: Load & select vital signs
    df = load_data("../Dataset.csv")
    vital_cols = ['HR','O2Sat','Temp','SBP','MAP','DBP','Resp','SepsisLabel']
    df = df[vital_cols].copy()
    
    # Step 2: Gentle cleaning
    df = safe_clean_data(df)
    
    # Step 3: Feature engineering
    print("Creating features...")
    df = create_features(df)
    
    # Step 4: Early labels
    df = create_early_label(df, horizon=6)
    
    # Step 5: Prepare data - FIXED
    X = df.drop(['SepsisLabel', 'EarlyLabel'], axis=1)  # ← NO PatientID
    y = df['EarlyLabel']
    
    print(f"Features: {X.shape[1]}, Positive cases: {y.sum():,}")
    
    # Step 6: Balance (1 positive : 5 negative)
    df_train = X.copy()
    df_train['label'] = y
    pos = df_train[df_train['label'] == 1]
    neg_needed = min(len(pos)*5, len(df_train[df_train['label'] == 0]))
    neg = df_train[df_train['label'] == 0].sample(n=neg_needed, random_state=42)
    
    df_train = pd.concat([pos, neg]).sample(frac=1, random_state=42).reset_index(drop=True)
    X_train = df_train.drop('label', axis=1)
    y_train = df_train['label']
    
    print(f"Training set: {X_train.shape[0]:,} samples ({y_train.mean():.1%} positive)")
    
    # Step 7: Train models
    print("Training XGBoost...")
    model_store.xgb = train_xgboost(X_train, y_train)
    
    print("Training Isolation Forest...")
    model_store.iso = train_isolation_forest(X_train, y_train)
    
    print("SUCCESS: Training complete!")
    print("Models saved: model_store.xgb, model_store.iso")

if __name__ == "__main__":
    train_model()