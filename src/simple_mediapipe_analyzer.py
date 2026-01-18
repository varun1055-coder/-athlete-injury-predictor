#!/usr/bin/env python3
"""
Simple MediaPipe-based Athlete Injury Predictor
Reliable single-person analysis with guaranteed predictions
"""
import cv2
import numpy as np
import pandas as pd
import mediapipe as mp
from pathlib import Path
import joblib
from typing import Tuple, Dict, List

# MediaPipe setup
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_FILE = BASE_DIR / "models" / "pose_model.pkl"

def calculate_angle(a, b, c):
    """Calculate angle between three points"""
    a = np.array(a)
    b = np.array(b) 
    c = np.array(c)
    
    radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
    angle = np.abs(radians*180.0/np.pi)
    
    if angle > 180.0:
        angle = 360-angle
        
    return angle

def extract_pose_features(video_path: str, max_frames: int = 300) -> Dict:
    """Extract pose features from video using MediaPipe"""
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")
    
    # Initialize MediaPipe Pose
    pose = mp_pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        smooth_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )
    
    left_knee_angles = []
    right_knee_angles = []
    frame_count = 0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Process every 3rd frame
    step = max(1, total_frames // max_frames) if total_frames > max_frames else 1
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
                
            if frame_count % step == 0:
                # Convert BGR to RGB
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                
                # Process the frame
                results = pose.process(rgb_frame)
                
                if results.pose_landmarks:
                    landmarks = results.pose_landmarks.landmark
                    
                    # Get key points for knee angle calculation
                    try:
                        # Left leg points
                        left_hip = [landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].x,
                                   landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].y]
                        left_knee = [landmarks[mp_pose.PoseLandmark.LEFT_KNEE.value].x,
                                    landmarks[mp_pose.PoseLandmark.LEFT_KNEE.value].y]
                        left_ankle = [landmarks[mp_pose.PoseLandmark.LEFT_ANKLE.value].x,
                                     landmarks[mp_pose.PoseLandmark.LEFT_ANKLE.value].y]
                        
                        # Right leg points
                        right_hip = [landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].x,
                                    landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].y]
                        right_knee = [landmarks[mp_pose.PoseLandmark.RIGHT_KNEE.value].x,
                                     landmarks[mp_pose.PoseLandmark.RIGHT_KNEE.value].y]
                        right_ankle = [landmarks[mp_pose.PoseLandmark.RIGHT_ANKLE.value].x,
                                      landmarks[mp_pose.PoseLandmark.RIGHT_ANKLE.value].y]
                        
                        # Calculate knee angles
                        left_angle = calculate_angle(left_hip, left_knee, left_ankle)
                        right_angle = calculate_angle(right_hip, right_knee, right_ankle)
                        
                        left_knee_angles.append(left_angle)
                        right_knee_angles.append(right_angle)
                        
                    except (IndexError, AttributeError):
                        # Skip frame if landmarks are not properly detected
                        pass
            
            frame_count += 1
            
            # Break if we've processed enough frames
            if len(left_knee_angles) >= max_frames // step:
                break
                
    finally:
        cap.release()
        pose.close()
    
    if len(left_knee_angles) < 5:
        raise ValueError("Not enough pose data detected. Try a different video or check if person is clearly visible.")
    
    # Calculate statistics
    features = {
        'mean_left': np.mean(left_knee_angles),
        'mean_right': np.mean(right_knee_angles),
        'std_left': np.std(left_knee_angles),
        'std_right': np.std(right_knee_angles),
        'min_left': np.min(left_knee_angles),
        'min_right': np.min(right_knee_angles),
        'max_left': np.max(left_knee_angles),
        'max_right': np.max(right_knee_angles),
        'frames_analyzed': len(left_knee_angles),
        'raw_left_angles': left_knee_angles,
        'raw_right_angles': right_knee_angles
    }
    
    return features

def predict_injury_risk(features: Dict, age: int, gender: str, movement: str) -> Dict:
    """Predict injury risk using extracted features"""
    
    # Prepare feature vector for ML model
    feature_vector = np.array([[
        features['mean_left'],
        features['mean_right'], 
        features['std_left'],
        features['std_right'],
        features['min_left'],
        features['min_right'],
        features['max_left'],
        features['max_right']
    ]])
    
    # Add age and gender features
    age_norm = age / 120.0
    gender_flag = 1.0 if gender.upper() == 'F' else 0.0
    feature_vector = np.hstack([feature_vector, np.array([[age_norm, gender_flag]])])
    
    # Try to load and use trained model
    risk_score = 0.5
    prediction = "UNKNOWN"
    
    if MODEL_FILE.exists():
        try:
            model = joblib.load(MODEL_FILE)
            if hasattr(model, 'predict_proba'):
                proba = model.predict_proba(feature_vector)[0]
                risk_score = proba[1]  # Probability of risky class
            else:
                pred = model.predict(feature_vector)[0]
                risk_score = float(pred)
            
            prediction = "RISKY" if risk_score >= 0.5 else "SAFE"
            
        except Exception as e:
            print(f"Model prediction failed: {e}")
            # Fallback to rule-based prediction
            risk_score = calculate_rule_based_risk(features, age, gender, movement)
            prediction = "RISKY" if risk_score >= 0.5 else "SAFE"
    else:
        # Rule-based prediction if no model available
        risk_score = calculate_rule_based_risk(features, age, gender, movement)
        prediction = "RISKY" if risk_score >= 0.5 else "SAFE"
    
    return {
        'prediction': prediction,
        'risk_score': risk_score,
        'confidence': min(1.0, max(0.0, abs(risk_score - 0.5) * 2))
    }

def calculate_rule_based_risk(features: Dict, age: int, gender: str, movement: str) -> float:
    """Calculate risk using rule-based approach"""
    
    base_risk = 0.3
    
    # Age factor
    if age > 35:
        base_risk += 0.1
    elif age < 20:
        base_risk += 0.05
    
    # Gender factor (females typically higher ACL risk)
    if gender.upper() == 'F':
        base_risk += 0.1
    
    # Movement variability (high std indicates inconsistent movement)
    avg_std = (features['std_left'] + features['std_right']) / 2
    if avg_std > 25:
        base_risk += 0.2
    elif avg_std > 15:
        base_risk += 0.1
    
    # Extreme angles
    min_angle = min(features['min_left'], features['min_right'])
    if min_angle < 90:  # Very deep knee flexion
        base_risk += 0.15
    
    # Sport-specific adjustments
    sport_risk = {
        'football': 0.1,
        'rugby': 0.15,
        'basketball': 0.1,
        'tennis': 0.05,
        'soccer': 0.1
    }
    base_risk += sport_risk.get(movement.lower(), 0.05)
    
    return min(1.0, base_risk)

def generate_advice(features: Dict, prediction_result: Dict, age: int, gender: str, movement: str) -> Dict:
    """Generate personalized advice based on analysis"""
    
    advice_parts = []
    injury_type = "general"
    
    # Risk-based advice
    if prediction_result['prediction'] == "RISKY":
        advice_parts.append("⚠️ HIGH RISK DETECTED")
        advice_parts.append("• Consider immediate form review with a coach")
        advice_parts.append("• Focus on controlled, consistent movements")
        advice_parts.append("• Strengthen supporting muscle groups")
        injury_type = "knee_injury"
    else:
        advice_parts.append("✅ LOW RISK - Good movement patterns")
        advice_parts.append("• Maintain current training approach")
        advice_parts.append("• Continue monitoring movement quality")
    
    # Knee-specific advice
    avg_std = (features['std_left'] + features['std_right']) / 2
    if avg_std > 20:
        advice_parts.append("• High movement variability detected")
        advice_parts.append("• Work on consistency and balance training")
    
    # Angle-specific advice
    min_angle = min(features['min_left'], features['min_right'])
    if min_angle < 100:
        advice_parts.append("• Deep knee flexion observed")
        advice_parts.append("• Focus on quadriceps strengthening")
        advice_parts.append("• Practice controlled deceleration")
    
    # Sport-specific advice
    sport_advice = {
        'football': ["• Focus on proper landing mechanics", "• Use appropriate protective gear"],
        'rugby': ["• Emphasize contact preparation", "• Strengthen core and legs"],
        'basketball': ["• Work on jump-landing technique", "• Improve lateral stability"],
        'tennis': ["• Focus on footwork and positioning", "• Strengthen rotational muscles"],
        'soccer': ["• Practice controlled cutting movements", "• Improve balance and agility"]
    }
    
    if movement.lower() in sport_advice:
        advice_parts.extend(sport_advice[movement.lower()])
    
    # Age/gender specific advice
    if age > 35:
        advice_parts.append("• Consider longer warm-up periods")
        advice_parts.append("• Focus on flexibility and mobility")
    
    if gender.upper() == 'F':
        advice_parts.append("• Pay special attention to ACL injury prevention")
        advice_parts.append("• Include neuromuscular training")
    
    return {
        'injury_type': injury_type,
        'advice': " | ".join(advice_parts)
    }

def analyze_video(video_path: str, age: int = 25, gender: str = "M", movement: str = "general") -> Dict:
    """Complete video analysis pipeline"""
    
    try:
        # Step 1: Extract pose features
        features = extract_pose_features(video_path)
        
        # Step 2: Predict injury risk
        prediction_result = predict_injury_risk(features, age, gender, movement)
        
        # Step 3: Generate advice
        advice_result = generate_advice(features, prediction_result, age, gender, movement)
        
        # Combine results
        result = {
            'success': True,
            'prediction': prediction_result['prediction'],
            'risk_score': prediction_result['risk_score'],
            'confidence': prediction_result['confidence'],
            'injury_type': advice_result['injury_type'],
            'advice': advice_result['advice'],
            'features': {
                'left_knee_mean': features['mean_left'],
                'right_knee_mean': features['mean_right'],
                'left_knee_std': features['std_left'],
                'right_knee_std': features['std_right'],
                'frames_analyzed': features['frames_analyzed']
            },
            'parameters': {
                'age': age,
                'gender': gender,
                'movement': movement
            }
        }
        
        return result
        
    except Exception as e:
        return {
            'success': False,
            'error': str(e),
            'prediction': 'ERROR',
            'risk_score': 0.0,
            'advice': f'Analysis failed: {str(e)}'
        }

if __name__ == "__main__":
    # Test the analyzer
    test_video = "data/uploads/d21094967f954bd191ef689cc587b777.mp4"
    if Path(test_video).exists():
        result = analyze_video(test_video, age=25, gender="M", movement="football")
        print("Analysis Result:")
        print(f"Prediction: {result['prediction']}")
        print(f"Risk Score: {result['risk_score']:.3f}")
        print(f"Advice: {result['advice'][:100]}...")
    else:
        print("Test video not found")
