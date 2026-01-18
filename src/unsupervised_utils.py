from __future__ import annotations
from pathlib import Path
from typing import Dict, Tuple, Optional
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

FEATURE_COLS = ["mean_l","mean_r","std_l","std_r","min_l","min_r","max_l","max_r","age_norm","gflag"]

def build_feature_matrix(df: pd.DataFrame) -> np.ndarray:
    X = df[["mean_l","mean_r","std_l","std_r","min_l","min_r","max_l","max_r"]].astype(float).values
    age_norm = df.get("age", pd.Series(25, index=df.index)).fillna(25).clip(0,120).astype(float)/120.0
    gflag = df.get("gender", pd.Series("M", index=df.index)).fillna("M").astype(str).str.upper().map(lambda x: 1.0 if x=="F" else 0.0).astype(float)
    X = np.hstack([X, age_norm.values.reshape(-1,1), gflag.values.reshape(-1,1)])
    return X

def train_isoforest_for_sport(df: pd.DataFrame, sport: Optional[str], random_state: int = 42) -> IsolationForest:
    X = build_feature_matrix(df)
    # contamination is a hyperparameter; small proportion considered anomalies
    model = IsolationForest(n_estimators=200, contamination=0.15, random_state=random_state)
    model.fit(X)
    return model

def score_isoforest(model: IsolationForest, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    # decision_function: higher is more normal; negative indicates outliers
    dec = model.decision_function(X)
    # convert to a 0..1 anomaly probability via min-max on training-like scale heuristic
    # Here we use a sigmoid over a scaled decision function for stability
    prob_anom = 1/(1+np.exp(5*dec))
    pred = (prob_anom > 0.5).astype(int)  # 1 = risky/anomaly
    return pred, prob_anom

def get_model_path(sport: Optional[str]) -> Path:
    name = f"isoforest_{sport}.pkl" if sport else "isoforest_global.pkl"
    return MODEL_DIR / name

def save_model(model: IsolationForest, sport: Optional[str]):
    joblib.dump(model, get_model_path(sport))

def load_model(sport: Optional[str]) -> Optional[IsolationForest]:
    p = get_model_path(sport)
    return joblib.load(p) if p.exists() else None
