from pathlib import Path
import sys
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

BASE_DIR = Path(__file__).resolve().parents[1]
FEATURES_CSV = BASE_DIR / "data" / "pose_features.csv"
MODEL_FILE = BASE_DIR / "models" / "pose_model.pkl"

MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)

def safe_int(v, default):
    try:
        if pd.isna(v):
            return default
        return int(v)
    except Exception:
        return default

def main():
    if not FEATURES_CSV.exists():
        print("Missing pose features file:", FEATURES_CSV)
        sys.exit(1)

    df = pd.read_csv(FEATURES_CSV)
    # Drop rows with no pose data
    df = df.dropna(subset=["mean_l", "mean_r"])
    if df.empty:
        print("No pose features to train on.")
        sys.exit(1)

    # Prepare features
    feat_cols = ["mean_l","mean_r","std_l","std_r","min_l","min_r","max_l","max_r"]
    X = df[feat_cols].astype(float).values
    # optional profile
    if "age" in df.columns:
        age_norm = df["age"].fillna(25).clip(0,120).astype(float) / 120.0
    else:
        age_norm = pd.Series(25/120.0, index=df.index)
    gflag = df.get("gender", pd.Series("M", index=df.index)).fillna("M").astype(str).str.upper().map(lambda x: 1.0 if x=="F" else 0.0).astype(float)
    X = np.hstack([X, age_norm.values.reshape(-1,1), gflag.values.reshape(-1,1)])

    if "label" not in df.columns:
        print("labels missing in pose_features.csv. Add 'label' column (safe/risky).")
        sys.exit(1)
    y = (df["label"].astype(str).str.strip().str.lower() == "risky").astype(int).values
    bases = df["base"].values

    # Split by base (group)
    unique_bases = np.unique(bases)
    if len(unique_bases) >= 2:
        # attempt stratified by base label if possible
        base_df = df[["base","label"]].drop_duplicates()
        y_base = (base_df["label"].astype(str).str.strip().str.lower() == "risky").astype(int).values
        try:
            train_bases, test_bases = train_test_split(unique_bases, test_size=0.2, random_state=42, stratify=y_base)
        except Exception:
            # fallback
            import numpy as _np
            rng = _np.random.default_rng(42)
            n_test = max(1, int(round(0.2 * len(unique_bases))))
            idx = rng.choice(len(unique_bases), size=n_test, replace=False)
            test_bases = unique_bases[idx]
            train_bases = [b for i,b in enumerate(unique_bases) if i not in set(idx)]
    else:
        train_bases, test_bases = unique_bases, []

    train_set = set(train_bases)
    mask_tr = np.array([b in train_set for b in bases], dtype=bool)
    Xtr, Xte, ytr, yte = X[mask_tr], X[~mask_tr], y[mask_tr], y[~mask_tr]

    clf = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=42, class_weight="balanced")
    clf.fit(Xtr, ytr)

    if len(Xte):
        pred = clf.predict(Xte)
        acc = accuracy_score(yte, pred)
        print(f"Trained pose model. Samples: {len(X)}, train {len(Xtr)}, test {len(Xte)}, Test Acc: {acc*100:.2f}%")
    else:
        pred = clf.predict(Xtr)
        acc = accuracy_score(ytr, pred)
        print(f"Trained pose model (train-only). Samples: {len(X)}, Train Acc: {acc*100:.2f}%")

    joblib.dump(clf, MODEL_FILE)
    print("Saved pose model to", MODEL_FILE)

if __name__ == "__main__":
    main()