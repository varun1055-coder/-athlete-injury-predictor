from __future__ import annotations
from pathlib import Path
import argparse
import sys
import numpy as np
import json
from unsupervised_utils import load_model, score_isoforest

BASE_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = BASE_DIR / "src"
sys.path.append(str(SRC_DIR))
from extract_pose_features import extract_knee_sequence

def build_feature_vector(feats8: np.ndarray, age: int = 25, gender: str = "M") -> np.ndarray:
    age_norm = float(min(max(age, 0), 120)) / 120.0
    gflag = 1.0 if (str(gender).strip().upper() == "F") else 0.0
    return np.concatenate([feats8.astype(np.float32), np.array([age_norm, gflag], dtype=np.float32)])

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--video", required=True)
    p.add_argument("--movement", default=None)
    p.add_argument("--age", type=int, default=25)
    p.add_argument("--gender", default="M")
    args = p.parse_args()

    feats = extract_knee_sequence(args.video, max_frames=200)
    if feats is None:
        print(json.dumps({"ok": False, "error": "No pose landmarks detected"}))
        return 2

    x = build_feature_vector(feats, args.age, args.gender).reshape(1, -1)
    sport = args.movement.lower() if args.movement else None

    model = load_model(sport) or load_model(None)
    if model is None:
        print(json.dumps({"ok": False, "error": "No unsupervised model found. Train first."}))
        return 3

    pred, prob = score_isoforest(model, x)
    label = "risky" if int(pred[0]) == 1 else "safe"
    out = {"ok": True, "label": label, "risk_score": float(prob[0])}
    print(json.dumps(out, indent=2))
    return 0

if __name__ == "__main__":
    sys.exit(main())
