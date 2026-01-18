"""
Multi-Player Real-Time Tracking System

This module adds multi-player detection with per-player tracking, buffers,
BRI calculation with fallback, and separate suggestions for each player.

Features:
- Multi-player detection using YOLO + IOUTracker
- Per-player 2-3 second keypoint + bbox buffer
- Same BRI calculation code for each player
- Simple fallback model if BRI fails
- Separate colored boxes and labels (Player 1, Player 2, etc.)
- Per-player history (cleared after 1.5 sec absence)
- JSON array output each frame
"""

import time
import numpy as np
from collections import deque
from typing import Dict, List, Optional, Tuple, Any


# ============================================================================
# PLAYER DATA BUFFER - Keeps 2-3 seconds of data per player
# ============================================================================

class PlayerDataBuffer:
    """
    Rolling buffer that keeps 2-3 seconds of keypoints and bbox for one player.
    
    At 30 FPS:
    - 2 seconds = 60 frames
    - 3 seconds = 90 frames
    
    We use max_duration_sec to configure this.
    """
    
    def __init__(self, max_duration_sec: float = 2.5, fps: float = 30.0):
        self.max_frames = int(max_duration_sec * fps)
        self.fps = fps
        
        # Rolling buffers using deque with max length
        self.keypoints_buffer = deque(maxlen=self.max_frames)
        self.bbox_buffer = deque(maxlen=self.max_frames)
        self.timestamp_buffer = deque(maxlen=self.max_frames)
        self.angles_left = deque(maxlen=self.max_frames)
        self.angles_right = deque(maxlen=self.max_frames)
    
    def add_frame(self, keypoints: List, bbox: Tuple, timestamp: float, 
                  angle_left: Optional[float] = None, angle_right: Optional[float] = None):
        """Add one frame of data to the buffer"""
        self.keypoints_buffer.append(keypoints)
        self.bbox_buffer.append(bbox)
        self.timestamp_buffer.append(timestamp)
        
        if angle_left is not None:
            self.angles_left.append(angle_left)
        if angle_right is not None:
            self.angles_right.append(angle_right)
    
    def get_recent_angles(self) -> Tuple[List[float], List[float]]:
        """Get all recent knee angles from buffer"""
        return list(self.angles_left), list(self.angles_right)
    
    def get_latest_bbox(self) -> Optional[Tuple]:
        """Get the most recent bounding box"""
        if self.bbox_buffer:
            return self.bbox_buffer[-1]
        return None
    
    def get_latest_keypoints(self) -> Optional[List]:
        """Get the most recent keypoints"""
        if self.keypoints_buffer:
            return self.keypoints_buffer[-1]
        return None
    
    def get_buffer_duration(self) -> float:
        """Get current buffer duration in seconds"""
        if len(self.timestamp_buffer) < 2:
            return 0.0
        return self.timestamp_buffer[-1] - self.timestamp_buffer[0]
    
    def is_empty(self) -> bool:
        """Check if buffer has no data"""
        return len(self.keypoints_buffer) == 0
    
    def clear(self):
        """Clear all buffer data"""
        self.keypoints_buffer.clear()
        self.bbox_buffer.clear()
        self.timestamp_buffer.clear()
        self.angles_left.clear()
        self.angles_right.clear()


# ============================================================================
# PLAYER HISTORY - Stores BRI/fallback scores + suggestions per player
# ============================================================================

class PlayerHistory:
    """
    Stores history of BRI scores and suggestions for one player.
    Automatically resets if player leaves for 1.5 seconds.
    """
    
    def __init__(self, track_id: int, reset_timeout: float = 1.5):
        self.track_id = track_id
        self.reset_timeout = reset_timeout
        self.last_seen_time = time.time()
        
        # History storage
        self.bri_history = []
        self.fallback_history = []
        self.suggestion_history = []
        self.feature_history = []
        self.timestamps = []
    
    def update_seen(self):
        """Mark player as seen (update last seen time)"""
        self.last_seen_time = time.time()
    
    def should_reset(self, current_time: Optional[float] = None) -> bool:
        """Check if history should be reset (player gone > 1.5 sec)"""
        if current_time is None:
            current_time = time.time()
        return (current_time - self.last_seen_time) > self.reset_timeout
    
    def add_update(self, timestamp: float, bri: Optional[float], fallback: Optional[float],
                   suggestion: str, features: Dict):
        """Add a new update to history"""
        self.timestamps.append(timestamp)
        self.bri_history.append(bri)
        self.fallback_history.append(fallback)
        self.suggestion_history.append(suggestion)
        self.feature_history.append(features)
        self.last_seen_time = timestamp
    
    def get_latest(self) -> Dict:
        """Get the most recent data"""
        if not self.timestamps:
            return {}
        return {
            'timestamp': self.timestamps[-1],
            'bri': self.bri_history[-1],
            'fallback': self.fallback_history[-1],
            'suggestion': self.suggestion_history[-1],
            'features': self.feature_history[-1]
        }
    
    def get_average_bri(self) -> Optional[float]:
        """Get average BRI from history (ignoring None values)"""
        valid = [b for b in self.bri_history if b is not None]
        if valid:
            return float(np.mean(valid))
        return None
    
    def clear(self):
        """Clear all history"""
        self.bri_history.clear()
        self.fallback_history.clear()
        self.suggestion_history.clear()
        self.feature_history.clear()
        self.timestamps.clear()


# ============================================================================
# MULTI-PLAYER TRACKER - Manages all players with their buffers and history
# ============================================================================

class MultiPlayerTracker:
    """
    Main class that manages multiple players.
    
    Uses IOUTracker for tracking and maintains per-player:
    - Data buffer (2-3 sec of keypoints + bbox)
    - History (BRI scores + suggestions)
    - Color assignment for visualization
    """
    
    # Colors for different players (BGR format for OpenCV)
    PLAYER_COLORS = [
        (0, 255, 0),    # Green - Player 1
        (255, 0, 0),    # Blue - Player 2
        (0, 0, 255),    # Red - Player 3
        (255, 255, 0),  # Cyan - Player 4
        (255, 0, 255),  # Magenta - Player 5
        (0, 255, 255),  # Yellow - Player 6
        (128, 0, 255),  # Orange - Player 7
        (255, 128, 0),  # Light Blue - Player 8
    ]
    
    def __init__(self, iou_threshold: float = 0.4, max_age: int = 15,
                 buffer_duration: float = 2.5, fps: float = 30.0):
        """
        Initialize multi-player tracker.
        
        Args:
            iou_threshold: IOU threshold for tracking (0.4 = 40% overlap needed)
            max_age: Max frames a track survives without detection
            buffer_duration: How many seconds of data to keep per player (2-3 sec)
            fps: Frames per second of the video/camera
        """
        from simple_tracker import IOUTracker
        
        self.tracker = IOUTracker(iou_thresh=iou_threshold, max_age=max_age)
        self.buffer_duration = buffer_duration
        self.fps = fps
        
        # Per-player storage
        self.player_buffers: Dict[int, PlayerDataBuffer] = {}
        self.player_histories: Dict[int, PlayerHistory] = {}
        self.player_numbers: Dict[int, int] = {}  # track_id -> player number (1, 2, 3...)
        self.next_player_number = 1
    
    def update_tracks(self, detections: List[Tuple[int, int, int, int]]) -> Dict[int, Tuple]:
        """
        Update tracker with new detections and return current tracks.
        
        Args:
            detections: List of bboxes [(x1, y1, x2, y2), ...]
        
        Returns:
            Dict of {track_id: bbox} for active tracks
        """
        current_time = time.time()
        current_tracks = self.tracker.update(detections)
        
        # Assign player numbers to new tracks
        for track_id in current_tracks:
            if track_id not in self.player_numbers:
                self.player_numbers[track_id] = self.next_player_number
                self.next_player_number += 1
        
        # Clean up buffers for tracks that are gone
        active_ids = set(current_tracks.keys())
        for tid in list(self.player_buffers.keys()):
            if tid not in active_ids:
                del self.player_buffers[tid]
        
        # Clean up histories for tracks gone too long (1.5 sec)
        for tid in list(self.player_histories.keys()):
            if self.player_histories[tid].should_reset(current_time):
                del self.player_histories[tid]
                # Also clean up player number so it can be reused later
                if tid in self.player_numbers:
                    del self.player_numbers[tid]
        
        return current_tracks
    
    def add_player_data(self, track_id: int, keypoints: List, bbox: Tuple,
                        angle_left: Optional[float] = None, angle_right: Optional[float] = None):
        """Add frame data for a specific player"""
        # Create buffer if needed
        if track_id not in self.player_buffers:
            self.player_buffers[track_id] = PlayerDataBuffer(
                max_duration_sec=self.buffer_duration,
                fps=self.fps
            )
        
        timestamp = time.time()
        self.player_buffers[track_id].add_frame(
            keypoints, bbox, timestamp, angle_left, angle_right
        )
    
    def get_player_buffer(self, track_id: int) -> Optional[PlayerDataBuffer]:
        """Get buffer for a specific player"""
        return self.player_buffers.get(track_id)
    
    def get_player_history(self, track_id: int) -> PlayerHistory:
        """Get or create history for a player"""
        if track_id not in self.player_histories:
            self.player_histories[track_id] = PlayerHistory(track_id)
        return self.player_histories[track_id]
    
    def get_player_number(self, track_id: int) -> int:
        """Get the display number for a player (1, 2, 3...)"""
        return self.player_numbers.get(track_id, track_id)
    
    def get_player_color(self, track_id: int) -> Tuple[int, int, int]:
        """Get color for a specific player"""
        player_num = self.get_player_number(track_id)
        color_idx = (player_num - 1) % len(self.PLAYER_COLORS)
        return self.PLAYER_COLORS[color_idx]


# ============================================================================
# KNEE ANGLE CALCULATION - Same code as original
# ============================================================================

def calculate_knee_angle(hip: np.ndarray, knee: np.ndarray, ankle: np.ndarray) -> float:
    """
    Calculate knee angle from hip, knee, ankle positions.
    This is the SAME code used in the single-player system.
    
    Args:
        hip: [x, y] position of hip
        knee: [x, y] position of knee
        ankle: [x, y] position of ankle
    
    Returns:
        Knee angle in degrees (0-180)
    """
    radians = np.arctan2(ankle[1] - knee[1], ankle[0] - knee[0]) - \
              np.arctan2(hip[1] - knee[1], hip[0] - knee[0])
    angle = np.abs(radians * 180.0 / np.pi)
    if angle > 180.0:
        angle = 360 - angle
    return angle


# ============================================================================
# FEATURE EXTRACTION - Same code as original
# ============================================================================

def extract_biomechanical_features(angles_left: List[float], angles_right: List[float]) -> Dict[str, float]:
    """
    Extract biomechanical features from knee angles.
    This is the SAME feature extraction used in the single-player system.
    
    Args:
        angles_left: List of left knee angles
        angles_right: List of right knee angles
    
    Returns:
        Dictionary with mean, std, min, max for both knees
    """
    if not angles_left or not angles_right:
        # Default features if no data
        return {
            'mean_l': 150.0, 'mean_r': 150.0,
            'std_l': 10.0, 'std_r': 10.0,
            'min_l': 140.0, 'min_r': 140.0,
            'max_l': 160.0, 'max_r': 160.0
        }
    
    return {
        'mean_l': float(np.mean(angles_left)),
        'mean_r': float(np.mean(angles_right)),
        'std_l': float(np.std(angles_left)) if len(angles_left) > 1 else 10.0,
        'std_r': float(np.std(angles_right)) if len(angles_right) > 1 else 10.0,
        'min_l': float(np.min(angles_left)),
        'min_r': float(np.min(angles_right)),
        'max_l': float(np.max(angles_left)),
        'max_r': float(np.max(angles_right))
    }


# ============================================================================
# BRI CALCULATION - Same code as original
# ============================================================================

def calculate_bri(features: Dict[str, float], sport: str = 'general') -> Tuple[float, bool]:
    """
    Calculate Biomechanical Risk Index (BRI).
    This is the SAME BRI calculation used in the single-player system.
    
    Args:
        features: Dictionary with mean_l, mean_r, std_l, std_r
        sport: Sport type for safe range lookup
    
    Returns:
        Tuple of (bri_score, success_flag)
        - bri_score: 0-1 risk score
        - success_flag: True if calculation succeeded, False if failed
    """
    try:
        # Sport-specific safe knee angle ranges
        SPORT_SAFE_RANGES = {
            'football': (120, 165),
            'rugby': (115, 165),
            'basketball': (125, 170),
            'soccer': (120, 165),
            'tennis': (130, 175),
            'volleyball': (125, 170),
            'pickleball': (130, 175),
            'skydiving': (110, 160),
            'water-diving': (100, 150),
            'general': (120, 170)
        }
        
        # BRI weights
        ALPHA = 0.5  # Angle deviation weight
        BETA = 0.3   # Asymmetry weight
        GAMMA = 0.2  # Variability weight
        
        safe_range = SPORT_SAFE_RANGES.get(sport.lower(), SPORT_SAFE_RANGES['general'])
        min_safe, max_safe = safe_range
        
        mean_l = features.get('mean_l', 150.0)
        mean_r = features.get('mean_r', 150.0)
        std_l = features.get('std_l', 10.0)
        std_r = features.get('std_r', 10.0)
        
        # Validate values
        if not (0 < mean_l < 360 and 0 < mean_r < 360):
            return 0.5, False
        
        # 1. Angle deviation from safe range
        avg_angle = (mean_l + mean_r) / 2
        if min_safe <= avg_angle <= max_safe:
            angle_dev = 0.0
        elif avg_angle < min_safe:
            angle_dev = (min_safe - avg_angle) / min_safe
        else:
            angle_dev = (avg_angle - max_safe) / 50.0
        angle_dev = min(1.0, max(0.0, angle_dev))
        
        # 2. Asymmetry (left-right difference)
        asymmetry = abs(mean_l - mean_r) / 20.0
        asymmetry = min(1.0, max(0.0, asymmetry))
        
        # 3. Variability (movement inconsistency)
        avg_std = (std_l + std_r) / 2
        variability = avg_std / 25.0
        variability = min(1.0, max(0.0, variability))
        
        # Combine with weights
        bri = ALPHA * angle_dev + BETA * asymmetry + GAMMA * variability
        bri = min(1.0, max(0.0, bri))
        
        return bri, True
        
    except Exception as e:
        print(f"BRI calculation failed: {e}")
        return 0.5, False


# ============================================================================
# SIMPLE FALLBACK MODEL - Used when BRI fails
# ============================================================================

def fallback_risk_model(features: Dict[str, float]) -> float:
    """
    Simple fallback model to estimate risk when BRI fails.
    
    This is a NEW simple model that uses basic heuristics:
    - High variability (std) = higher risk
    - Extreme angles = higher risk
    - Large asymmetry = higher risk
    
    Returns:
        Risk score 0-1
    """
    try:
        mean_l = features.get('mean_l', 150.0)
        mean_r = features.get('mean_r', 150.0)
        std_l = features.get('std_l', 10.0)
        std_r = features.get('std_r', 10.0)
        
        risk = 0.0
        
        # Check for extreme angles (< 90 or > 175)
        avg_angle = (mean_l + mean_r) / 2
        if avg_angle < 100:
            risk += 0.4  # Deep flexion risk
        elif avg_angle > 170:
            risk += 0.3  # Near extension risk
        elif avg_angle < 120:
            risk += 0.2  # Moderate flexion
        
        # Check for high variability
        avg_std = (std_l + std_r) / 2
        if avg_std > 20:
            risk += 0.3  # Very unstable movement
        elif avg_std > 15:
            risk += 0.2  # Unstable movement
        elif avg_std > 10:
            risk += 0.1  # Slightly variable
        
        # Check for asymmetry
        asymmetry = abs(mean_l - mean_r)
        if asymmetry > 15:
            risk += 0.3  # High asymmetry
        elif asymmetry > 10:
            risk += 0.2  # Moderate asymmetry
        elif asymmetry > 5:
            risk += 0.1  # Slight asymmetry
        
        return min(1.0, risk)
        
    except Exception:
        return 0.5  # Unknown risk


# ============================================================================
# SUGGESTION GENERATOR - Separate suggestions for each player
# ============================================================================

def generate_player_suggestion(bri: Optional[float], fallback: Optional[float],
                                features: Dict[str, float], player_number: int) -> str:
    """
    Generate personalized suggestion for a specific player.
    
    Args:
        bri: BRI score (None if failed)
        fallback: Fallback score (None if not used)
        features: Biomechanical features
        player_number: Player number (1, 2, 3...)
    
    Returns:
        Suggestion string for this player
    """
    # Determine which score to use
    if bri is not None:
        score = bri
        score_type = "BRI"
    elif fallback is not None:
        score = fallback
        score_type = "Fallback"
    else:
        return f"Player {player_number}: Unable to assess risk. Please maintain proper form."
    
    # Get features
    mean_l = features.get('mean_l', 150.0)
    mean_r = features.get('mean_r', 150.0)
    std_l = features.get('std_l', 10.0)
    std_r = features.get('std_r', 10.0)
    asymmetry = abs(mean_l - mean_r)
    avg_std = (std_l + std_r) / 2
    avg_angle = (mean_l + mean_r) / 2
    
    # Determine risk level
    if score < 0.3:
        risk_level = "LOW"
    elif score < 0.6:
        risk_level = "MEDIUM"
    else:
        risk_level = "HIGH"
    
    # Build suggestion based on specific issues
    suggestions = []
    
    # Angle-based suggestions
    if avg_angle < 110:
        suggestions.append("Avoid excessive knee flexion")
    elif avg_angle > 165:
        suggestions.append("Maintain slight knee bend")
    
    # Asymmetry-based suggestions
    if asymmetry > 15:
        suggestions.append("Balance weight evenly on both legs")
    elif asymmetry > 8:
        suggestions.append("Work on symmetrical movement patterns")
    
    # Variability-based suggestions
    if avg_std > 20:
        suggestions.append("Focus on controlled, steady movements")
    elif avg_std > 12:
        suggestions.append("Improve movement consistency")
    
    # Risk-level specific advice
    if risk_level == "HIGH":
        suggestions.append("Consider taking a break to prevent injury")
    elif risk_level == "MEDIUM":
        suggestions.append("Monitor form closely")
    
    # Combine into final suggestion
    if suggestions:
        suggestion_text = "; ".join(suggestions)
    else:
        suggestion_text = "Good form! Maintain current technique"
    
    return f"Player {player_number} ({risk_level} risk): {suggestion_text}"


# ============================================================================
# MAIN PROCESSING FUNCTION - Process one frame for all players
# ============================================================================

def process_multi_player_frame(
    tracker: MultiPlayerTracker,
    detections: List[Dict],  # List of {bbox, keypoints} for each detected person
    sport: str = 'general'
) -> List[Dict[str, Any]]:
    """
    Process one frame and return JSON array with all player info.
    
    Args:
        tracker: MultiPlayerTracker instance
        detections: List of detections, each with:
            - 'bbox': (x1, y1, x2, y2)
            - 'keypoints': MediaPipe landmarks or similar
        sport: Sport type for BRI calculation
    
    Returns:
        List of JSON-like dicts for each player:
        [
            {
                "track_id": 1,
                "player_number": 1,
                "bbox": [x1, y1, x2, y2],
                "color": [0, 255, 0],
                "label": "Player 1",
                "bri": 0.35,
                "fallback_score": null,
                "risk_level": "MEDIUM",
                "risk_score": 0.35,
                "suggestion": "...",
                "features": {...},
                "using_fallback": false
            },
            ...
        ]
    """
    # Extract bboxes for tracker update
    bboxes = [d['bbox'] for d in detections]
    
    # Update tracker to get current tracks
    current_tracks = tracker.update_tracks(bboxes)
    
    # Match detections to tracks (by bbox overlap)
    def match_detection_to_track(det_bbox, tracks):
        """Find which track_id matches this detection bbox"""
        from simple_tracker import iou
        best_tid, best_iou = None, 0.0
        for tid, track_bbox in tracks.items():
            i = iou(det_bbox, track_bbox)
            if i > best_iou:
                best_iou, best_tid = i, tid
        return best_tid if best_iou > 0.3 else None
    
    # Process each detection
    results = []
    
    for det in detections:
        bbox = det['bbox']
        keypoints = det.get('keypoints', [])
        
        # Skip if no keypoints - likely a false positive detection
        if not keypoints or len(keypoints) < 33:
            continue
        
        # Match to track
        track_id = match_detection_to_track(bbox, current_tracks)
        if track_id is None:
            continue
        
        # Calculate knee angles from keypoints
        angle_left = None
        angle_right = None
        
        if keypoints and len(keypoints) >= 33:
            # MediaPipe pose landmarks indices:
            # 23 = left hip, 25 = left knee, 27 = left ankle
            # 24 = right hip, 26 = right knee, 28 = right ankle
            try:
                # Left knee angle - lower visibility threshold
                lh_vis = keypoints[23].visibility if hasattr(keypoints[23], 'visibility') else 0
                lk_vis = keypoints[25].visibility if hasattr(keypoints[25], 'visibility') else 0
                la_vis = keypoints[27].visibility if hasattr(keypoints[27], 'visibility') else 0
                
                if lh_vis > 0.3 and lk_vis > 0.3 and la_vis > 0.3:
                    hip_l = np.array([keypoints[23].x, keypoints[23].y])
                    knee_l = np.array([keypoints[25].x, keypoints[25].y])
                    ankle_l = np.array([keypoints[27].x, keypoints[27].y])
                    angle_left = calculate_knee_angle(hip_l, knee_l, ankle_l)
                
                # Right knee angle - lower visibility threshold
                rh_vis = keypoints[24].visibility if hasattr(keypoints[24], 'visibility') else 0
                rk_vis = keypoints[26].visibility if hasattr(keypoints[26], 'visibility') else 0
                ra_vis = keypoints[28].visibility if hasattr(keypoints[28], 'visibility') else 0
                
                if rh_vis > 0.3 and rk_vis > 0.3 and ra_vis > 0.3:
                    hip_r = np.array([keypoints[24].x, keypoints[24].y])
                    knee_r = np.array([keypoints[26].x, keypoints[26].y])
                    ankle_r = np.array([keypoints[28].x, keypoints[28].y])
                    angle_right = calculate_knee_angle(hip_r, knee_r, ankle_r)
                
                left_str = f"{angle_left:.1f}" if angle_left is not None else "None"
                right_str = f"{angle_right:.1f}" if angle_right is not None else "None"
                print(f"  🦵 Track {track_id}: L={left_str}° R={right_str}°")
            except Exception as e:
                print(f"  ❌ Angle calc error: {e}")
        
        # If angles not visible, use default values so player still shows
        if angle_left is None:
            angle_left = 150.0  # Default neutral angle
        if angle_right is None:
            angle_right = 150.0  # Default neutral angle
        
        # Add data to player buffer
        tracker.add_player_data(track_id, keypoints, bbox, angle_left, angle_right)
        
        # Get buffer and extract features
        buffer = tracker.get_player_buffer(track_id)
        if buffer is None or buffer.is_empty():
            print(f"  ⚠️ Track {track_id}: buffer empty, skipping")
            continue
        
        angles_left, angles_right = buffer.get_recent_angles()
        
        # Need at least 1 frame of data (reduced from 3 for faster response)
        if len(angles_left) < 1 or len(angles_right) < 1:
            print(f"  ⏳ Track {track_id}: waiting for angles (L:{len(angles_left)}, R:{len(angles_right)})")
            continue
        
        print(f"  ✅ Track {track_id}: processing with {len(angles_left)} angles")
        
        # Extract features
        features = extract_biomechanical_features(angles_left, angles_right)
        
        # Calculate BRI
        bri, bri_success = calculate_bri(features, sport)
        
        # Use fallback if BRI fails
        fallback_score = None
        using_fallback = False
        
        if not bri_success or bri is None:
            fallback_score = fallback_risk_model(features)
            using_fallback = True
            risk_score = fallback_score
        else:
            risk_score = bri
        
        # Determine risk level
        if risk_score < 0.3:
            risk_level = "LOW"
        elif risk_score < 0.6:
            risk_level = "MEDIUM"
        else:
            risk_level = "HIGH"
        
        # Get player number and color
        player_number = tracker.get_player_number(track_id)
        color = tracker.get_player_color(track_id)
        
        # Generate suggestion
        suggestion = generate_player_suggestion(
            bri if bri_success else None,
            fallback_score,
            features,
            player_number
        )
        
        # Update player history
        history = tracker.get_player_history(track_id)
        history.add_update(
            timestamp=time.time(),
            bri=bri if bri_success else None,
            fallback=fallback_score,
            suggestion=suggestion,
            features=features
        )
        
        # Build result object
        result = {
            "track_id": track_id,
            "player_number": player_number,
            "bbox": list(bbox),
            "color": list(color),
            "label": f"Player {player_number}",
            "bri": bri if bri_success else None,
            "fallback_score": fallback_score,
            "risk_level": risk_level,
            "risk_score": round(risk_score, 3),
            "risk_percent": int(risk_score * 100),
            "suggestion": suggestion,
            "features": features,
            "using_fallback": using_fallback,
            "buffer_frames": len(angles_left),
            "buffer_duration_sec": round(buffer.get_buffer_duration(), 2)
        }
        
        results.append(result)
    
    # Sort by player number for consistent output
    results.sort(key=lambda x: x['player_number'])
    
    return results


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def create_tracker(iou_threshold: float = 0.4, max_age: int = 15,
                   buffer_duration: float = 2.5, fps: float = 30.0) -> MultiPlayerTracker:
    """
    Create and return a MultiPlayerTracker instance.
    
    Args:
        iou_threshold: IOU threshold for tracking (default 0.4)
        max_age: Max frames before track is removed (default 15 = 0.5 sec @ 30fps)
        buffer_duration: Seconds of data to keep per player (default 2.5 sec)
        fps: Video/camera FPS (default 30)
    
    Returns:
        MultiPlayerTracker instance ready to use
    """
    return MultiPlayerTracker(
        iou_threshold=iou_threshold,
        max_age=max_age,
        buffer_duration=buffer_duration,
        fps=fps
    )


def get_risk_color_hex(risk_level: str) -> str:
    """Get hex color for risk level (for web display)"""
    colors = {
        "LOW": "#28a745",     # Green
        "MEDIUM": "#ffc107",  # Yellow
        "HIGH": "#dc3545"     # Red
    }
    return colors.get(risk_level, "#6c757d")  # Gray default
