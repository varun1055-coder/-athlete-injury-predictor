from __future__ import annotations
"""
Run multi-person detection + tracking + pose per-person on a video file.

Outputs a CSV with per-track aggregated features and risk, and prints a summary.
Uses YOLO (ultralytics) if available; falls back to OpenCV HOG person detector.
"""
import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import pandas as pd

from yolo_detector import get_person_detector
from simple_tracker import IOUTracker
from extract_pose_features import get_angle

BASE_DIR = Path(__file__).resolve().parents[1]
OUT_DIR = BASE_DIR / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def crop_safe(frame, box: Tuple[int,int,int,int]):
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box
    x1 = max(0, min(w-1, x1))
    x2 = max(0, min(w-1, x2))
    y1 = max(0, min(h-1, y1))
    y2 = max(0, min(h-1, y2))
    if x2 <= x1 or y2 <= y1:
        return None
    return frame[y1:y2, x1:x2]


def pose_knee_angles_seq(frame_bgr) -> Tuple[float,float] | None:
    # Lazy import mediapipe inside function to avoid slowing startup
    import mediapipe as mp
    mp_pose = mp.solutions.pose
    pose = mp_pose.Pose(static_image_mode=True, model_complexity=1, min_detection_confidence=0.4)
    try:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        res = pose.process(rgb)
        if not res.pose_landmarks:
            return None
        lm = res.pose_landmarks.landmark
        lh = [lm[mp_pose.PoseLandmark.LEFT_HIP.value].x, lm[mp_pose.PoseLandmark.LEFT_HIP.value].y]
        lk = [lm[mp_pose.PoseLandmark.LEFT_KNEE.value].x, lm[mp_pose.PoseLandmark.LEFT_KNEE.value].y]
        la = [lm[mp_pose.PoseLandmark.LEFT_ANKLE.value].x, lm[mp_pose.PoseLandmark.LEFT_ANKLE.value].y]
        rh = [lm[mp_pose.PoseLandmark.RIGHT_HIP.value].x, lm[mp_pose.PoseLandmark.RIGHT_HIP.value].y]
        rk = [lm[mp_pose.PoseLandmark.RIGHT_KNEE.value].x, lm[mp_pose.PoseLandmark.RIGHT_KNEE.value].y]
        ra = [lm[mp_pose.PoseLandmark.RIGHT_ANKLE.value].x, lm[mp_pose.PoseLandmark.RIGHT_ANKLE.value].y]
        la_ang = get_angle(lh, lk, la)
        ra_ang = get_angle(rh, rk, ra)
        return float(la_ang), float(ra_ang)
    finally:
        pose.close()


def generate_individual_advice(features: Dict[str,float], label: str, movement: str | None, age: int | None, gender: str | None) -> Tuple[str, str]:
    """Generate personalized injury advice and suggestions for an individual athlete."""
    try:
        from advice import get_advice
        from dynamic_pose_advice import get_dynamic_advice
    except ImportError:
        return "general", "No specific advice available"
    
    # Get general advice
    injury_type, base_suggestion = get_advice(movement or "general", label, 1, age or 25, gender or "M")
    
    # Get dynamic pose advice for knees
    left_advice = get_dynamic_advice(features.get("mean_l", 0), features.get("std_l", 0))
    right_advice = get_dynamic_advice(features.get("mean_r", 0), features.get("std_r", 0))
    
    # Combine suggestions
    detailed_suggestion = f"{base_suggestion} | Left knee: {left_advice} | Right knee: {right_advice}"
    
    # Add risk-specific advice
    if label == "risky":
        detailed_suggestion += " | ⚠️ HIGH RISK: Consider immediate form review and rest."
    else:
        detailed_suggestion += " | ✅ SAFE: Continue with current technique, maintain awareness."
    
    return injury_type, detailed_suggestion


def agg_features(angle_list: List[Tuple[float,float]]) -> Dict[str, float] | None:
    if not angle_list:
        return None
    A = np.array(angle_list, dtype=float)
    feat = np.concatenate([A.mean(0), A.std(0), A.min(0), A.max(0)])
    return {
        "mean_l": float(feat[0]), "mean_r": float(feat[1]),
        "std_l": float(feat[2]), "std_r": float(feat[3]),
        "min_l": float(feat[4]), "min_r": float(feat[5]),
        "max_l": float(feat[6]), "max_r": float(feat[7]),
    }


def score_risk(features: Dict[str,float], age: int | None, gender: str | None, movement: str | None = None) -> Tuple[str, float, str, str]:
    # Try supervised model first; fallback to unsupervised iso-forest
    import joblib
    model_super = BASE_DIR / "models" / "pose_model.pkl"
    Xrow = np.array([[features[k] for k in ["mean_l","mean_r","std_l","std_r","min_l","min_r","max_l","max_r"]]], dtype=float)
    age_norm = (float(age) if age is not None else 25.0)/120.0
    gflag = 1.0 if str(gender or "M").upper() == "F" else 0.0
    Xrow = np.hstack([Xrow, np.array([[age_norm, gflag]], dtype=float)])
    
    label = "safe"
    risk_score = 0.4
    
    # Supervised
    if model_super.exists():
        try:
            clf = joblib.load(model_super)
            prob = getattr(clf, "predict_proba", None)
            if prob is not None:
                risk_score = float(prob(Xrow)[0,1])
                label = "risky" if risk_score >= 0.5 else "safe"
            else:
                pred = int(clf.predict(Xrow)[0])
                label = "risky" if pred == 1 else "safe"
                risk_score = float(pred)
        except Exception:
            # Unsupervised fallback
            from unsupervised_utils import load_model, score_isoforest
            model = load_model(None)
            if model is not None:
                pred, prob = score_isoforest(model, Xrow)
                label = "risky" if int(pred[0]) == 1 else "safe"
                risk_score = float(prob[0])
    else:
        # Unsupervised fallback
        from unsupervised_utils import load_model, score_isoforest
        model = load_model(None)
        if model is not None:
            pred, prob = score_isoforest(model, Xrow)
            label = "risky" if int(pred[0]) == 1 else "safe"
            risk_score = float(prob[0])
    
    # Generate individual advice and suggestions
    injury_type, suggestion = generate_individual_advice(features, label, movement, age, gender)
    
    return label, risk_score, injury_type, suggestion


def run(video_path: Path | str, movement: str | None, age: int | None, gender: str | None, step: int = 3, max_frames: int = 1200) -> Path:
    # Convert to Path object if string is passed
    if isinstance(video_path, str):
        video_path = Path(video_path)
    
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    detector = get_person_detector(prefer_yolo=True)
    tracker = IOUTracker(iou_thresh=0.35, max_age=12)
    track_angles: Dict[int, List[Tuple[float,float]]] = {}

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret or frame is None or frame_idx >= max_frames:
            break
        if frame_idx % step != 0:
            frame_idx += 1
            continue

        boxes = detector.detect(frame)
        tracks = tracker.update(boxes)
        for tid, bbox in tracks.items():
            crop = crop_safe(frame, bbox)
            if crop is None:
                continue
            ang = pose_knee_angles_seq(crop)
            if ang is not None:
                track_angles.setdefault(tid, []).append(ang)

        frame_idx += 1

    cap.release()

    # Aggregate per track
    rows = []
    for tid, seq in track_angles.items():
        feats = agg_features(seq)
        if feats is None:
            continue
        label, risk, injury_type, suggestion = score_risk(feats, age=age, gender=gender, movement=movement)
        row = {
            "video": video_path.name,
            "track_id": tid,
            "movement": movement,
            **feats,
            "age": age,
            "gender": gender,
            "label": label,
            "risk_score": risk,
            "injury_type": injury_type,
            "suggestion": suggestion,
            "frames": len(seq)*step,
        }
        rows.append(row)

    if not rows:
        print("No valid tracks/pose found.")
    df = pd.DataFrame(rows)
    out_csv = OUT_DIR / f"multi_person_{video_path.stem}.csv"
    df.to_csv(out_csv, index=False)
    print(f"Wrote per-track results to {out_csv} ({len(df)} tracks)")
    return out_csv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True, help="Path to input video file")
    ap.add_argument("--movement", default=None, help="Sport/movement label (optional)")
    ap.add_argument("--age", type=int, default=None)
    ap.add_argument("--gender", type=str, default=None)
    ap.add_argument("--step", type=int, default=3, help="Process every Nth frame")
    ap.add_argument("--max-frames", type=int, default=1200)
    args = ap.parse_args()

    video_path = Path(args.video)
    out = run(video_path=video_path, movement=args.movement, age=args.age, gender=args.gender, step=args.step, max_frames=args.max_frames)
    print("Output:", out)


if __name__ == "__main__":
    main()
