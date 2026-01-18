from pathlib import Path
import cv2
import mediapipe as mp
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
VID_DIR = BASE_DIR / "data" / "videos"
OUT_CSV = BASE_DIR / "data" / "pose_features.csv"

def get_angle(a, b, c):
    ba = np.array(a) - np.array(b)
    bc = np.array(c) - np.array(b)
    cos_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
    angle = np.arccos(np.clip(cos_angle, -1.0, 1.0))
    return np.degrees(angle)

def extract_knee_sequence(video_path, max_frames=200):
    mp_pose = mp.solutions.pose
    # Primary pass: streaming mode with slightly lower thresholds and higher complexity
    pose = mp_pose.Pose(
        static_image_mode=False,
        model_complexity=2,
        smooth_landmarks=True,
        min_detection_confidence=0.4,
        min_tracking_confidence=0.4,
    )
    cap = cv2.VideoCapture(str(video_path))
    seq = []
    cnt = 0
    while True:
        ret, frame = cap.read()
        if not ret or frame is None or cnt >= max_frames:
            break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(rgb)
        if results.pose_landmarks:
            lm = results.pose_landmarks.landmark
            try:
                lh = [lm[mp_pose.PoseLandmark.LEFT_HIP.value].x, lm[mp_pose.PoseLandmark.LEFT_HIP.value].y]
                lk = [lm[mp_pose.PoseLandmark.LEFT_KNEE.value].x, lm[mp_pose.PoseLandmark.LEFT_KNEE.value].y]
                la = [lm[mp_pose.PoseLandmark.LEFT_ANKLE.value].x, lm[mp_pose.PoseLandmark.LEFT_ANKLE.value].y]
                rh = [lm[mp_pose.PoseLandmark.RIGHT_HIP.value].x, lm[mp_pose.PoseLandmark.RIGHT_HIP.value].y]
                rk = [lm[mp_pose.PoseLandmark.RIGHT_KNEE.value].x, lm[mp_pose.PoseLandmark.RIGHT_KNEE.value].y]
                ra = [lm[mp_pose.PoseLandmark.RIGHT_ANKLE.value].x, lm[mp_pose.PoseLandmark.RIGHT_ANKLE.value].y]
                la_ang = get_angle(lh, lk, la)
                ra_ang = get_angle(rh, rk, ra)
                seq.append([la_ang, ra_ang])
            except Exception:
                pass
        cnt += 1
    cap.release()
    pose.close()
    if not seq:
        # Fallback pass: static image mode tries detection on each frame independently
        cap2 = cv2.VideoCapture(str(video_path))
        pose2 = mp_pose.Pose(
            static_image_mode=True,
            model_complexity=2,
            smooth_landmarks=True,
            min_detection_confidence=0.35,
            min_tracking_confidence=0.35,
        )
        cnt2 = 0
        while True:
            ret2, frame2 = cap2.read()
            if not ret2 or frame2 is None or cnt2 >= max_frames:
                break
            rgb2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2RGB)
            results2 = pose2.process(rgb2)
            if results2.pose_landmarks:
                lm = results2.pose_landmarks.landmark
                try:
                    lh = [lm[mp_pose.PoseLandmark.LEFT_HIP.value].x, lm[mp_pose.PoseLandmark.LEFT_HIP.value].y]
                    lk = [lm[mp_pose.PoseLandmark.LEFT_KNEE.value].x, lm[mp_pose.PoseLandmark.LEFT_KNEE.value].y]
                    la = [lm[mp_pose.PoseLandmark.LEFT_ANKLE.value].x, lm[mp_pose.PoseLandmark.LEFT_ANKLE.value].y]
                    rh = [lm[mp_pose.PoseLandmark.RIGHT_HIP.value].x, lm[mp_pose.PoseLandmark.RIGHT_HIP.value].y]
                    rk = [lm[mp_pose.PoseLandmark.RIGHT_KNEE.value].x, lm[mp_pose.PoseLandmark.RIGHT_KNEE.value].y]
                    ra = [lm[mp_pose.PoseLandmark.RIGHT_ANKLE.value].x, lm[mp_pose.PoseLandmark.RIGHT_ANKLE.value].y]
                    la_ang = get_angle(lh, lk, la)
                    ra_ang = get_angle(rh, rk, ra)
                    seq.append([la_ang, ra_ang])
                except Exception:
                    pass
            cnt2 += 1
        cap2.release()
        pose2.close()
        if not seq:
            return None
    A = np.array(seq)
    # mean, std, min, max for left and right knees
    features = np.concatenate([
        A.mean(axis=0), A.std(axis=0), A.min(axis=0), A.max(axis=0)
    ]).astype(float)
    return features  # 8 values

def main():
    # support flat and nested sport folders with multiple extensions
    exts = ("*.mp4","*.mov","*.m4v","*.avi","*.webm")
    vids = []
    for e in exts:
        vids += list(VID_DIR.glob(e))
        vids += list(VID_DIR.glob(f"*/*{e[1:]}"))
    vids = sorted(set(vids))
    if not vids:
        print("No videos found in", VID_DIR)
        return

    rows = []
    for v in vids:
        base = v.stem
        # infer movement from parent folder if nested
        try:
            movement = v.parent.name if v.parent != VID_DIR else None
        except Exception:
            movement = None
        feats = extract_knee_sequence(v)
        row = {"file": v.name, "base": base, "movement": movement}
        if feats is None:
            row.update({
                "mean_l": None, "mean_r": None,
                "std_l": None, "std_r": None,
                "min_l": None, "min_r": None,
                "max_l": None, "max_r": None,
            })
        else:
            row.update({
                "mean_l": float(feats[0]), "mean_r": float(feats[1]),
                "std_l": float(feats[2]), "std_r": float(feats[3]),
                "min_l": float(feats[4]), "min_r": float(feats[5]),
                "max_l": float(feats[6]), "max_r": float(feats[7]),
            })
        rows.append(row)

    df = pd.DataFrame(rows)
    # Merge labels.csv if present — handle missing columns robustly
    labels_path = BASE_DIR / "data" / "labels.csv"
    if labels_path.exists():
        lbl = pd.read_csv(labels_path)
        if "file" not in lbl.columns:
            print("labels.csv found but missing 'file' column; skipping merge.")
        else:
            lbl["base"] = lbl["file"].apply(lambda x: Path(str(x)).stem)
            # ensure expected columns exist
            for c in ("label", "age", "gender"):
                if c not in lbl.columns:
                    lbl[c] = None
            df = df.merge(lbl[["base", "label", "age", "gender"]], on="base", how="left")

    # If movement missing, try to infer from file naming convention like sport_basename.mp4
    if "movement" in df.columns:
        df["movement"] = df["movement"].fillna("").replace({"": None})
        infer = df["file"].astype(str).str.split("_").str[0].str.lower()
        df.loc[df["movement"].isna(), "movement"] = infer[df["movement"].isna()]

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)
    print("Wrote pose features to", OUT_CSV)

if __name__ == "__main__":
    main()