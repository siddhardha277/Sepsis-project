import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from model import hybrid_prediction
import model_store
from train import train_model

# Load trained models
if model_store.xgb is None or model_store.iso is None:
    print("Model not found -> Training once...")
    train_model()

xgb = model_store.xgb
iso = model_store.iso

# 12-HOUR SEPSIS PREDICTION DATA (Gradual deterioration)
data = {
    "HR":    [82, 88, 95, 105, 115, 125, 135, 145, 152, 158, 165, 172],   # Increasing tachycardia
    "O2Sat": [97, 96, 94, 91, 88, 85, 82, 79, 76, 73, 70, 68],            # Progressive desaturation
    "Temp":  [98.8, 99.3, 99.9, 100.8, 101.7, 102.5, 103.2, 103.8, 104.3, 104.7, 105.1, 105.4],  # Rising fever
    "SBP":   [118, 114, 108, 102, 95, 88, 82, 76, 71, 66, 62, 58],        # Falling blood pressure
    "MAP":   [84, 80, 76, 71, 66, 61, 57, 53, 49, 46, 43, 40],            # MAP decline
    "DBP":   [78, 74, 70, 66, 61, 57, 53, 49, 46, 43, 40, 37],
    "Resp":  [16, 18, 21, 24, 27, 30, 33, 36, 39, 42, 45, 48]             # Increasing respiratory distress
}

df = pd.DataFrame(data)
df['SepsisLabel'] = 0

# 12-HOUR ROLLING WINDOW FEATURES (Use 6h window for compatibility)
vitals = ['HR','O2Sat','Temp','SBP','MAP','DBP','Resp']
for col in vitals:
    df[f'{col}_mean'] = df[col].rolling(6, min_periods=1).mean()
    df[f'{col}_std']  = df[col].rolling(6, min_periods=1).std().fillna(0)
    df[f'{col}_min']  = df[col].rolling(6, min_periods=1).min()
    df[f'{col}_max']  = df[col].rolling(6, min_periods=1).max()

X = df.drop(['SepsisLabel'], axis=1)
y_pred, y_score = hybrid_prediction(xgb, iso, X)

threshold = 0.41

print("\n=== SEPSIS PREDICTION (12 HOURS) ===")
for i in range(len(y_score)):
    status = "SEPSIS" if y_score[i] > threshold else "NORMAL"
    print(f"Time {i+1}: Risk={y_score[i]:.2f} -> {status}")

recent_avg = np.mean(y_score[-3:])
if recent_avg > 0.3:
    print("\n[CRITICAL RISK] IMMINENT SEPSIS DETECTED WITHIN 12 HOURS")
elif recent_avg > 0.15:
    print("\n[HIGH RISK] Patient has high chance of developing sepsis")
else:
    print("\n[LOW RISK] Patient is stable")

# Plot
hours = np.arange(1, len(y_score)+1)
plt.figure(figsize=(12,6))
plt.plot(hours, y_score, marker='o', linewidth=3, color='crimson', label='Sepsis Risk Score')
plt.axhline(threshold, color='green', linestyle='--', label=f'Threshold={threshold}')
plt.fill_between(hours, y_score, threshold, where=(y_score > threshold), color='red', alpha=0.2)
plt.xticks(range(1,13))
plt.xlabel("Hour")
plt.ylabel("Risk Score")
plt.title("Sepsis Risk Trend")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("sepsis_12hr_prediction.png", dpi=300, bbox_inches='tight')
plt.show()