"""
Model Evaluation Script for BRG-Fusion Research

Compares performance of:
1. Random Forest (baseline supervised)
2. Isolation Forest (baseline unsupervised)
3. BRG-Fusion (our approach)

Metrics: Accuracy, Precision, Recall, F1-Score
Outputs: Comparison table, confusion matrices, ROC curves
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, auc
)
from sklearn.model_selection import train_test_split

# Add src to path for imports
BASE_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(BASE_DIR / "src"))

from biomechanical_risk_fusion import (
    BiomechanicalRiskIndex, DemographicRiskAdjuster, BRGFusionClassifier
)


def load_test_data(csv_path):
    """
    Load and prepare test dataset
    
    Expected columns:
    - mean_l, mean_r, std_l, std_r, min_l, min_r, max_l, max_r (features)
    - label (0=Safe, 1=Risky)
    - sport, age, gender (metadata)
    """
    df = pd.read_csv(csv_path)
    
    # Feature columns
    feature_cols = ['mean_l', 'mean_r', 'std_l', 'std_r', 'min_l', 'min_r', 'max_l', 'max_r']
    
    # Check required columns
    required = feature_cols + ['label']
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    
    X = df[feature_cols].values
    y = df['label'].values
    
    # Metadata for BRG-Fusion
    metadata = df[['sport', 'age', 'gender']].fillna({'sport': 'general', 'age': 25, 'gender': 'M'})
    
    return X, y, metadata, df


def evaluate_random_forest(X_test, y_test, model_path):
    """Evaluate Random Forest baseline"""
    print("\n" + "="*60)
    print("EVALUATING RANDOM FOREST (Baseline Supervised)")
    print("="*60)
    
    # Load model
    rf_model = joblib.load(model_path)
    
    # Predict
    y_pred_proba = rf_model.predict_proba(X_test)[:, 1]  # P(Risky)
    y_pred = (y_pred_proba >= 0.5).astype(int)
    
    # Metrics
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall:    {rec:.4f}")
    print(f"F1-Score:  {f1:.4f}")
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    print(f"\nConfusion Matrix:")
    print(cm)
    
    return {
        'model': 'Random Forest',
        'accuracy': acc,
        'precision': prec,
        'recall': rec,
        'f1': f1,
        'y_pred': y_pred,
        'y_pred_proba': y_pred_proba,
        'confusion_matrix': cm
    }


def evaluate_isolation_forest(X_test, y_test, model_path):
    """Evaluate Isolation Forest baseline"""
    print("\n" + "="*60)
    print("EVALUATING ISOLATION FOREST (Baseline Unsupervised)")
    print("="*60)
    
    # Load model
    iso_model = joblib.load(model_path)
    
    # Predict anomaly scores
    scores = iso_model.score_samples(X_test)
    
    # Normalize scores to [0, 1] (lower score = more anomalous = riskier)
    scores_norm = (scores - scores.min()) / (scores.max() - scores.min() + 1e-8)
    y_pred_proba = 1 - scores_norm  # Invert: higher = riskier
    
    # Threshold at 0.5 for binary classification
    y_pred = (y_pred_proba >= 0.5).astype(int)
    
    # Metrics
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall:    {rec:.4f}")
    print(f"F1-Score:  {f1:.4f}")
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    print(f"\nConfusion Matrix:")
    print(cm)
    
    return {
        'model': 'Isolation Forest',
        'accuracy': acc,
        'precision': prec,
        'recall': rec,
        'f1': f1,
        'y_pred': y_pred,
        'y_pred_proba': y_pred_proba,
        'confusion_matrix': cm
    }


def evaluate_brg_fusion(X_test, y_test, metadata, rf_path, iso_path):
    """Evaluate BRG-Fusion (our approach)"""
    print("\n" + "="*60)
    print("EVALUATING BRG-FUSION (Our Approach)")
    print("="*60)
    
    # Load models
    rf_model = joblib.load(rf_path)
    iso_model = joblib.load(iso_path)
    
    # Initialize BRG-Fusion components
    bri_calculator = BiomechanicalRiskIndex()
    demographic_adjuster = DemographicRiskAdjuster()
    
    # Predictions
    y_pred_list = []
    y_pred_proba_list = []
    
    for i in range(len(X_test)):
        # Extract features
        features = {
            'mean_l': X_test[i, 0],
            'mean_r': X_test[i, 1],
            'std_l': X_test[i, 2],
            'std_r': X_test[i, 3],
            'min_l': X_test[i, 4],
            'min_r': X_test[i, 5],
            'max_l': X_test[i, 6],
            'max_r': X_test[i, 7]
        }
        
        # Metadata
        sport = metadata.iloc[i]['sport']
        age = int(metadata.iloc[i]['age'])
        gender = metadata.iloc[i]['gender']
        
        # Compute BRI
        bri = bri_calculator.compute_bri(features, sport)
        
        # Random Forest probability
        p_rf = rf_model.predict_proba(X_test[i:i+1])[0][1]
        
        # Isolation Forest score
        iso_score = iso_model.score_samples(X_test[i:i+1])[0]
        # Normalize across dataset
        iso_scores_all = iso_model.score_samples(X_test)
        iso_norm = (iso_score - iso_scores_all.min()) / (iso_scores_all.max() - iso_scores_all.min() + 1e-8)
        a_iso = 1 - iso_norm  # Higher = riskier
        
        # Adaptive fusion
        base_risk = bri * p_rf + (1 - bri) * a_iso
        
        # Demographic adjustment
        age_factor = demographic_adjuster.age_factor(age)
        gender_factor = demographic_adjuster.gender_factor(gender)
        adjusted_risk = min(base_risk * age_factor * gender_factor, 1.0)
        
        y_pred_proba_list.append(adjusted_risk)
        y_pred_list.append(1 if adjusted_risk >= 0.5 else 0)
    
    y_pred = np.array(y_pred_list)
    y_pred_proba = np.array(y_pred_proba_list)
    
    # Metrics
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall:    {rec:.4f}")
    print(f"F1-Score:  {f1:.4f}")
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    print(f"\nConfusion Matrix:")
    print(cm)
    
    return {
        'model': 'BRG-Fusion',
        'accuracy': acc,
        'precision': prec,
        'recall': rec,
        'f1': f1,
        'y_pred': y_pred,
        'y_pred_proba': y_pred_proba,
        'confusion_matrix': cm
    }


def plot_comparison_table(results_list):
    """Generate comparison table"""
    print("\n" + "="*60)
    print("MODEL COMPARISON TABLE")
    print("="*60)
    
    df_results = pd.DataFrame(results_list)
    df_results = df_results[['model', 'accuracy', 'precision', 'recall', 'f1']]
    
    print(df_results.to_string(index=False))
    
    # Save to CSV
    output_path = BASE_DIR / "results" / "model_comparison.csv"
    output_path.parent.mkdir(exist_ok=True)
    df_results.to_csv(output_path, index=False)
    print(f"\n✓ Saved comparison table to: {output_path}")
    
    return df_results


def plot_confusion_matrices(results_list, y_test):
    """Plot confusion matrices for all models"""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    for i, result in enumerate(results_list):
        cm = result['confusion_matrix']
        
        sns.heatmap(
            cm, annot=True, fmt='d', cmap='Blues', ax=axes[i],
            xticklabels=['Safe', 'Risky'], yticklabels=['Safe', 'Risky']
        )
        axes[i].set_title(f"{result['model']}\nAccuracy: {result['accuracy']:.3f}")
        axes[i].set_xlabel('Predicted')
        axes[i].set_ylabel('Actual')
    
    plt.tight_layout()
    
    # Save
    output_path = BASE_DIR / "results" / "confusion_matrices.png"
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"✓ Saved confusion matrices to: {output_path}")
    plt.close()


def plot_roc_curves(results_list, y_test):
    """Plot ROC curves for all models"""
    plt.figure(figsize=(10, 8))
    
    for result in results_list:
        y_proba = result['y_pred_proba']
        
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        roc_auc = auc(fpr, tpr)
        
        plt.plot(fpr, tpr, linewidth=2, label=f"{result['model']} (AUC = {roc_auc:.3f})")
    
    # Diagonal reference line
    plt.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random Chance')
    
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('ROC Curves - Model Comparison', fontsize=14, fontweight='bold')
    plt.legend(loc='lower right', fontsize=11)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    
    # Save
    output_path = BASE_DIR / "results" / "roc_curves.png"
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"✓ Saved ROC curves to: {output_path}")
    plt.close()


def plot_metrics_bar_chart(df_results):
    """Plot bar chart comparing metrics"""
    fig, ax = plt.subplots(figsize=(12, 6))
    
    metrics = ['accuracy', 'precision', 'recall', 'f1']
    x = np.arange(len(metrics))
    width = 0.25
    
    for i, row in df_results.iterrows():
        model = row['model']
        values = [row[m] for m in metrics]
        ax.bar(x + i*width, values, width, label=model, alpha=0.8)
    
    ax.set_xlabel('Metrics', fontsize=12)
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title('Model Performance Comparison', fontsize=14, fontweight='bold')
    ax.set_xticks(x + width)
    ax.set_xticklabels(['Accuracy', 'Precision', 'Recall', 'F1-Score'])
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    ax.set_ylim([0, 1.0])
    
    plt.tight_layout()
    
    # Save
    output_path = BASE_DIR / "results" / "metrics_comparison.png"
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"✓ Saved metrics comparison to: {output_path}")
    plt.close()


def main():
    """Main evaluation pipeline"""
    print("="*60)
    print("BRG-FUSION MODEL EVALUATION")
    print("="*60)
    
    # Paths
    models_dir = BASE_DIR / "models"
    rf_model_path = models_dir / "rf_model.pkl"
    iso_model_path = models_dir / "iso_model.pkl"
    
    # Check if models exist
    if not rf_model_path.exists() or not iso_model_path.exists():
        print(f"\n⚠️  WARNING: Pre-trained models not found!")
        print(f"   Expected: {rf_model_path}")
        print(f"            {iso_model_path}")
        print(f"\n   Please train models first using train_pose_model.py")
        print(f"   Generating DEMO evaluation with synthetic data...\n")
        
        # Generate synthetic test data for demo
        np.random.seed(42)
        n_samples = 200
        
        # Features
        X_test = np.random.randn(n_samples, 8) * 10 + 150
        X_test = np.clip(X_test, 100, 180)
        
        # Labels (ground truth)
        y_test = np.random.randint(0, 2, n_samples)
        
        # Metadata
        sports = np.random.choice(['football', 'basketball', 'rugby'], n_samples)
        ages = np.random.randint(18, 40, n_samples)
        genders = np.random.choice(['M', 'F'], n_samples)
        metadata = pd.DataFrame({'sport': sports, 'age': ages, 'gender': genders})
        
        # Train dummy models
        from sklearn.ensemble import RandomForestClassifier, IsolationForest
        
        rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
        rf_model.fit(X_test, y_test)
        
        iso_model = IsolationForest(contamination=0.1, random_state=42)
        iso_model.fit(X_test)
        
        # Save dummy models
        models_dir.mkdir(exist_ok=True)
        joblib.dump(rf_model, rf_model_path)
        joblib.dump(iso_model, iso_model_path)
        
        print("✓ Created demo models for evaluation\n")
    
    else:
        # Load real test data
        data_path = BASE_DIR / "data" / "pose_features.csv"
        
        if data_path.exists():
            print(f"Loading test data from: {data_path}")
            X, y, metadata, df = load_test_data(data_path)
            
            # Train/test split (use last 20% as test)
            split_idx = int(len(X) * 0.8)
            X_test = X[split_idx:]
            y_test = y[split_idx:]
            metadata = metadata.iloc[split_idx:].reset_index(drop=True)
            
            print(f"Test samples: {len(X_test)}")
            print(f"Safe: {(y_test == 0).sum()}, Risky: {(y_test == 1).sum()}")
        else:
            print(f"⚠️  Test data not found at: {data_path}")
            print("   Using synthetic demo data...\n")
            
            # Synthetic data (same as above)
            np.random.seed(42)
            n_samples = 200
            X_test = np.random.randn(n_samples, 8) * 10 + 150
            X_test = np.clip(X_test, 100, 180)
            y_test = np.random.randint(0, 2, n_samples)
            sports = np.random.choice(['football', 'basketball', 'rugby'], n_samples)
            ages = np.random.randint(18, 40, n_samples)
            genders = np.random.choice(['M', 'F'], n_samples)
            metadata = pd.DataFrame({'sport': sports, 'age': ages, 'gender': genders})
    
    # Evaluate all models
    results = []
    
    # 1. Random Forest
    rf_results = evaluate_random_forest(X_test, y_test, rf_model_path)
    results.append(rf_results)
    
    # 2. Isolation Forest
    iso_results = evaluate_isolation_forest(X_test, y_test, iso_model_path)
    results.append(iso_results)
    
    # 3. BRG-Fusion
    brg_results = evaluate_brg_fusion(X_test, y_test, metadata, rf_model_path, iso_model_path)
    results.append(brg_results)
    
    # Generate comparison outputs
    df_comparison = plot_comparison_table(results)
    plot_confusion_matrices(results, y_test)
    plot_roc_curves(results, y_test)
    plot_metrics_bar_chart(df_comparison)
    
    print("\n" + "="*60)
    print("✓ EVALUATION COMPLETE")
    print("="*60)
    print(f"Results saved to: {BASE_DIR / 'results'}")
    print("  - model_comparison.csv")
    print("  - confusion_matrices.png")
    print("  - roc_curves.png")
    print("  - metrics_comparison.png")
    print("="*60)


if __name__ == "__main__":
    main()
