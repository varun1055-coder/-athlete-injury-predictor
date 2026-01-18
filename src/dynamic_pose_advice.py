import cv2
import mediapipe as mp
import numpy as np
from pathlib import Path

def get_angle(a, b, c):
    ba = np.array(a) - np.array(b)
    bc = np.array(c) - np.array(b)
    cos_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
    angle = np.arccos(np.clip(cos_angle, -1.0, 1.0))
    return np.degrees(angle)

def extract_knee_angles(video_path, max_frames=100):
    mp_pose = mp.solutions.pose
    pose = mp_pose.Pose(static_image_mode=False)
    cap = cv2.VideoCapture(str(video_path))
    angles = []
    count = 0
    while True:
        ret, frame = cap.read()
        if not ret or frame is None or count >= max_frames:
            break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(rgb)
        if results.pose_landmarks:
            lm = results.pose_landmarks.landmark
            left_hip = [lm[mp_pose.PoseLandmark.LEFT_HIP.value].x, lm[mp_pose.PoseLandmark.LEFT_HIP.value].y]
            left_knee = [lm[mp_pose.PoseLandmark.LEFT_KNEE.value].x, lm[mp_pose.PoseLandmark.LEFT_KNEE.value].y]
            left_ankle = [lm[mp_pose.PoseLandmark.LEFT_ANKLE.value].x, lm[mp_pose.PoseLandmark.LEFT_ANKLE.value].y]
            knee_angle = get_angle(left_hip, left_knee, left_ankle)
            right_hip = [lm[mp_pose.PoseLandmark.RIGHT_HIP.value].x, lm[mp_pose.PoseLandmark.RIGHT_HIP.value].y]
            right_knee = [lm[mp_pose.PoseLandmark.RIGHT_KNEE.value].x, lm[mp_pose.PoseLandmark.RIGHT_KNEE.value].y]
            right_ankle = [lm[mp_pose.PoseLandmark.RIGHT_ANKLE.value].x, lm[mp_pose.PoseLandmark.RIGHT_ANKLE.value].y]
            r_knee_angle = get_angle(right_hip, right_knee, right_ankle)
            angles.append([knee_angle, r_knee_angle])
        count += 1
    cap.release()
    pose.close()
    if not angles:
        return None, None
    angles = np.array(angles)
    left_mean, right_mean = angles.mean(axis=0)
    left_std, right_std = angles.std(axis=0)
    return (left_mean, left_std), (right_mean, right_std)

def get_dynamic_advice(knee_angle_mean, knee_angle_std):
    if knee_angle_mean < 160:
        return "Warning: Deep knee flexion detected. Risk of patellar injury. Strengthen quads and monitor form."
    if knee_angle_std > 10:
        return "High variability in knee angle. Possible instability. Focus on balance and controlled movement."
    return "Knee movement looks safe. Maintain current training."

if __name__ == "__main__":
    video_path = Path("data/videos/ath01_jump.mp4")
    left_stats, right_stats = extract_knee_angles(video_path)
    if left_stats is None or right_stats is None:
        print("No pose detected in video.")
    else:
        print(f"Left knee: mean={left_stats[0]:.1f}, std={left_stats[1]:.1f}")
        print(f"Right knee: mean={right_stats[0]:.1f}, std={right_stats[1]:.1f}")
        print("Left knee advice:", get_dynamic_advice(left_stats[0], left_stats[1]))
        print("Right knee advice:", get_dynamic_advice(right_stats[0], right_stats[1]))
