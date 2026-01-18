from __future__ import annotations
from pathlib import Path
import argparse
import json
import sys
import numpy as np
import joblib

BASE_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = BASE_DIR / "src"
MODEL_FILE = BASE_DIR / "models" / "pose_model.pkl"

sys.path.append(str(SRC_DIR))
from extract_pose_features import extract_knee_sequence  # type: ignore
from dynamic_pose_advice import get_dynamic_advice  # type: ignore
try:
    from advice import get_advice  # type: ignore
except Exception:
    def get_advice(movement, label, reps, age, gender):
        return ("unknown", "No advice available")


def build_feature_vector(feats8: np.ndarray, age, gender):
    age = 25 if age is None else int(age)
    gender = "M" if (gender is None or str(gender).strip() == "") else str(gender).strip().upper()
    age_norm = float(min(max(age, 0), 120)) / 120.0
    gflag = 1.0 if gender == "F" else 0.0
    return np.concatenate([feats8.astype(np.float32), np.array([age_norm, gflag], dtype=np.float32)])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--video", required=True)
    p.add_argument("--movement", default="football")
    p.add_argument("--reps", type=int, default=20)
    p.add_argument("--age", type=int, default=25)
    p.add_argument("--gender", default="M")
    args = p.parse_args()

    model = joblib.load(MODEL_FILE)
    feats = extract_knee_sequence(args.video, max_frames=200)
    if feats is None:
        print(json.dumps({"ok": False, "error": "No pose landmarks detected"}))
        return 2

    x = build_feature_vector(feats, args.age, args.gender).reshape(1, -1)
    pred = model.predict(x)[0]
    proba = model.predict_proba(x)[0] if hasattr(model, "predict_proba") else np.array([1 - int(pred), int(pred)])
    label = "risky" if int(pred) == 1 else "safe"
    risk_score = float(proba[1]) if len(proba) > 1 else (1.0 if label == "risky" else 0.0)

    left_mean, right_mean = float(feats[0]), float(feats[1])
    left_std, right_std = float(feats[2]), float(feats[3])
    dyn_left = get_dynamic_advice(left_mean, left_std)
    dyn_right = get_dynamic_advice(right_mean, right_std)
    injury, suggestion = get_advice(args.movement, label, args.reps, args.age, args.gender)
    suggestion = f"{suggestion} | Left knee: {dyn_left} | Right knee: {dyn_right}"

    out = {
        "ok": True,
        "label": label,
        "risk_score": risk_score,
        "injury": injury,
        "suggestion": suggestion,
        "age": args.age,
        "gender": args.gender,
        "angles": {
            "left_mean": left_mean, "right_mean": right_mean,
            "left_std": left_std, "right_std": right_std,
        },
    }
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
