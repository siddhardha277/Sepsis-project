import pandas as pd
import numpy as np

def load_data(filepath):
    """Load the sepsis dataset"""
    print("Loading data...")
    df = pd.read_csv(filepath)
    sepsis_count = df['SepsisLabel'].sum()
    print(f"Dataset: {len(df):,} rows, SepsisLabel=1: {sepsis_count:,}")
    return df

def clean_data(df):
    """Clean data - compatible with main.py"""
    print("Cleaning data...")
    
    # Remove rows with excessive missing values (>50% missing)
    missing_pct = df.isnull().mean()
    df = df.loc[:, missing_pct < 0.5]
    
    # Basic outlier removal
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if col != 'SepsisLabel':
            lower = df[col].quantile(0.01)
            upper = df[col].quantile(0.99)
            df = df[(df[col] >= lower) & (df[col] <= upper)]
    
    print(f"After cleaning: {len(df):,} rows")
    return df

def create_early_label(df, horizon=6):
    """Create early warning labels - SIMPLIFIED (no PatientID needed)"""
    print("Creating early labels...")
    
    # Just create EarlyLabel - no PatientID complexity
    df = df.copy()
    df['EarlyLabel'] = 0
    
    sepsis_indices = df[df['SepsisLabel'] == 1].index
    print(f"Real sepsis cases found: {len(sepsis_indices)}")
    
    for i in sepsis_indices:
        start_idx = max(0, i - horizon)
        df.loc[start_idx:i, 'EarlyLabel'] = 1
    
    print(f"Early positives created: {df['EarlyLabel'].sum():,}")
    return df