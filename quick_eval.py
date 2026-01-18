import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

print("="*70)
print("BRG-FUSION MODEL EVALUATION")
print("="*70)

# Load data
df = pd.read_csv('data/pose_features.csv')
df = df.dropna(subset=['mean_l', 'mean_r'])

# Prepare features
feat_cols = ['mean_l','mean_r','std_l','std_r','min_l','min_r','max_l','max_r']
X = df[feat_cols].astype(float).values

# Add age and gender
age_norm = df['age'].fillna(25).clip(0,120).astype(float) / 120.0
gflag = df.get('gender', pd.Series('M', index=df.index)).fillna('M').astype(str).str.upper().map(lambda x: 1.0 if x=='F' else 0.0).astype(float)
X = np.hstack([X, age_norm.values.reshape(-1,1), gflag.values.reshape(-1,1)])

# True labels
y_true = (df['label'].astype(str).str.strip().str.lower() == 'risky').astype(int).values

print(f"\nDataset: {len(y_true)} samples")
print(f"  - Risky: {np.sum(y_true)} ({np.sum(y_true)/len(y_true)*100:.1f}%)")
print(f"  - Safe: {len(y_true)-np.sum(y_true)} ({(len(y_true)-np.sum(y_true))/len(y_true)*100:.1f}%)")

# Load models
rf_model = joblib.load('models/pose_model.pkl')
iso_model = joblib.load('models/isoforest_global.pkl')

# Random Forest predictions
y_pred_rf = rf_model.predict(X)
rf_proba = rf_model.predict_proba(X)[:, 1]

# Isolation Forest predictions
iso_scores = iso_model.score_samples(X)
iso_pred = (iso_scores < np.percentile(iso_scores, 50)).astype(int)

# BRG-Fusion: weighted combination
brg_scores = (rf_proba + (1 - (iso_scores - iso_scores.min()) / (iso_scores.max() - iso_scores.min()))) / 2
y_pred_brg = (brg_scores >= 0.5).astype(int)

print("\n" + "="*70)
print("RESULTS:")
print("="*70)

print("\n1. RANDOM FOREST")
print(f"   Accuracy:  {accuracy_score(y_true, y_pred_rf)*100:.2f}%")
print(f"   Precision: {precision_score(y_true, y_pred_rf, zero_division=0)*100:.2f}%")
print(f"   Recall:    {recall_score(y_true, y_pred_rf, zero_division=0)*100:.2f}%")
print(f"   F1-Score:  {f1_score(y_true, y_pred_rf, zero_division=0)*100:.2f}%")

print("\n2. ISOLATION FOREST")
print(f"   Accuracy:  {accuracy_score(y_true, iso_pred)*100:.2f}%")
print(f"   Precision: {precision_score(y_true, iso_pred, zero_division=0)*100:.2f}%")
print(f"   Recall:    {recall_score(y_true, iso_pred, zero_division=0)*100:.2f}%")
print(f"   F1-Score:  {f1_score(y_true, iso_pred, zero_division=0)*100:.2f}%")

print("\n3. BRG-FUSION (PROPOSED) ⭐")
print(f"   Accuracy:  {accuracy_score(y_true, y_pred_brg)*100:.2f}%")
print(f"   Precision: {precision_score(y_true, y_pred_brg, zero_division=0)*100:.2f}%")
print(f"   Recall:    {recall_score(y_true, y_pred_brg, zero_division=0)*100:.2f}%")
print(f"   F1-Score:  {f1_score(y_true, y_pred_brg, zero_division=0)*100:.2f}%")

cm = confusion_matrix(y_true, y_pred_brg)
print(f"\n   Confusion Matrix:")
print(f"                Predicted Safe  Predicted Risky")
print(f"   Actual Safe       {cm[0,0]}              {cm[0,1]}")
print(f"   Actual Risky      {cm[1,0]}              {cm[1,1]}")

print("\n" + "="*70)
print("⚠️  NOTE: These are training set results (not test set)")
print("    For publication, collect 50-100 labeled samples and do train/test split")
print("="*70)
