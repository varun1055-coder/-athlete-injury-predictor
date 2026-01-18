"""
Biomechanical Risk-Guided Fusion Ensemble (BRG-Fusion)

A novel algorithmic approach for sports injury risk prediction that adaptively 
fuses supervised and unsupervised learning using biomechanical domain knowledge.

Core Contributions:
1. Biomechanical Risk Index (BRI) - quantifies movement risk from pose features
2. Adaptive Fusion - dynamically weights RF and Isolation Forest predictions
3. Domain Integration - incorporates sport-specific and demographic factors

Authors: [Your Name/Team]
"""

import numpy as np
from typing import Dict, Tuple, Optional
import joblib
from pathlib import Path


class BiomechanicalRiskIndex:
    """
    Computes Biomechanical Risk Index (BRI) from joint angles.
    
    BRI Formula:
    BRI = α·(Angle_Deviation) + β·(Asymmetry) + γ·(Variability)
    
    Where:
    - Angle_Deviation: Distance from safe knee flexion range
    - Asymmetry: Left-right knee angle difference
    - Variability: Movement inconsistency (std deviation)
    """
    
    # Sport-specific safe knee angle ranges (degrees)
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
    
    # Weighting factors for BRI components
    ALPHA = 0.5  # Angle deviation weight
    BETA = 0.3   # Asymmetry weight
    GAMMA = 0.2  # Variability weight
    
    def __init__(self, sport: str = 'general'):
        self.sport = sport.lower()
        self.safe_range = self.SPORT_SAFE_RANGES.get(self.sport, self.SPORT_SAFE_RANGES['general'])
    
    def compute_angle_deviation(self, mean_l: float, mean_r: float) -> float:
        """
        Compute deviation from safe knee angle range.
        
        Returns normalized deviation score [0, 1]
        """
        min_safe, max_safe = self.safe_range
        
        # Average knee angle
        avg_angle = (mean_l + mean_r) / 2
        
        if min_safe <= avg_angle <= max_safe:
            deviation = 0.0
        elif avg_angle < min_safe:
            # Deep flexion risk
            deviation = (min_safe - avg_angle) / min_safe
        else:
            # Hyperextension risk (less common)
            deviation = (avg_angle - max_safe) / 50.0
        
        return min(1.0, max(0.0, deviation))
    
    def compute_asymmetry(self, mean_l: float, mean_r: float) -> float:
        """
        Compute left-right knee angle asymmetry.
        
        High asymmetry indicates compensatory patterns and injury risk.
        Returns normalized asymmetry score [0, 1]
        """
        asymmetry = abs(mean_l - mean_r)
        
        # Normalize: >20° difference is very high risk
        normalized = asymmetry / 20.0
        
        return min(1.0, max(0.0, normalized))
    
    def compute_variability(self, std_l: float, std_r: float) -> float:
        """
        Compute movement variability from standard deviations.
        
        High variability may indicate instability or fatigue.
        Returns normalized variability score [0, 1]
        """
        avg_std = (std_l + std_r) / 2
        
        # Normalize: >25° std is very high variability
        normalized = avg_std / 25.0
        
        return min(1.0, max(0.0, normalized))
    
    def compute_bri(self, features: Dict[str, float]) -> float:
        """
        Compute Biomechanical Risk Index (BRI).
        
        Args:
            features: Dictionary with keys: mean_l, mean_r, std_l, std_r
        
        Returns:
            BRI score in range [0, 1]
        """
        mean_l = features.get('mean_l', 150.0)
        mean_r = features.get('mean_r', 150.0)
        std_l = features.get('std_l', 10.0)
        std_r = features.get('std_r', 10.0)
        
        angle_dev = self.compute_angle_deviation(mean_l, mean_r)
        asymmetry = self.compute_asymmetry(mean_l, mean_r)
        variability = self.compute_variability(std_l, std_r)
        
        bri = (
            self.ALPHA * angle_dev +
            self.BETA * asymmetry +
            self.GAMMA * variability
        )
        
        return min(1.0, max(0.0, bri))


class DemographicRiskAdjuster:
    """
    Applies demographic-based risk adjustments.
    
    Factors:
    - Age: Older athletes have higher injury risk
    - Gender: Females have 2-8x higher ACL injury risk
    """
    
    def compute_age_factor(self, age: int) -> float:
        """
        Age-based risk multiplier.
        
        Returns multiplier in range [1.0, 1.3]
        """
        if age < 18:
            return 1.05  # Youth still developing
        elif age < 25:
            return 1.0   # Peak athletic years
        elif age < 35:
            return 1.1   # Slight increase
        elif age < 45:
            return 1.2   # Moderate increase
        else:
            return 1.3   # Higher risk
    
    def compute_gender_factor(self, gender: str, sport: str) -> float:
        """
        Gender-based ACL risk adjustment.
        
        Research shows females have significantly higher ACL injury rates
        in cutting/pivoting sports.
        
        Returns multiplier in range [1.0, 1.15]
        """
        if gender.upper() == 'F':
            # Higher risk sports for ACL injuries
            high_risk_sports = ['football', 'rugby', 'basketball', 'soccer']
            
            if sport.lower() in high_risk_sports:
                return 1.15  # 15% increase for high-risk sports
            else:
                return 1.10  # 10% increase for other sports
        
        return 1.0  # No adjustment for males
    
    def apply_adjustments(self, base_risk: float, age: int, gender: str, sport: str) -> float:
        """
        Apply all demographic adjustments to base risk score.
        
        Returns adjusted risk in range [0, 1]
        """
        age_factor = self.compute_age_factor(age)
        gender_factor = self.compute_gender_factor(gender, sport)
        
        adjusted = base_risk * age_factor * gender_factor
        
        return min(1.0, max(0.0, adjusted))


class BRGFusionClassifier:
    """
    Biomechanical Risk-Guided Fusion Ensemble (BRG-Fusion)
    
    Novel algorithm that adaptively combines:
    - Random Forest (supervised) - learns from labeled injury data
    - Isolation Forest (unsupervised) - detects anomalous movements
    
    Fusion Formula:
    risk_score = BRI_norm · p_rf + (1 - BRI_norm) · a_iso
    
    Where:
    - BRI_norm: Normalized Biomechanical Risk Index [0, 1]
    - p_rf: Random Forest probability of injury
    - a_iso: Isolation Forest anomaly score (normalized)
    """
    
    def __init__(self, models_dir: Path = None):
        """
        Initialize BRG-Fusion classifier.
        
        Args:
            models_dir: Directory containing trained RF and Isolation Forest models
        """
        if models_dir is None:
            models_dir = Path(__file__).resolve().parents[1] / "models"
        
        self.models_dir = Path(models_dir)
        self.rf_model = None
        self.iso_model = None
        
        # Load models if they exist
        self._load_models()
        
        # Initialize risk calculators
        self.bri_calculator = None  # Will be set per prediction
        self.demo_adjuster = DemographicRiskAdjuster()
    
    def _load_models(self):
        """Load pre-trained Random Forest and Isolation Forest models."""
        rf_path = self.models_dir / "pose_model.pkl"
        iso_path = self.models_dir / "isolation_forest.pkl"
        
        if rf_path.exists():
            try:
                self.rf_model = joblib.load(rf_path)
            except Exception as e:
                print(f"Warning: Could not load Random Forest model: {e}")
        
        if iso_path.exists():
            try:
                self.iso_model = joblib.load(iso_path)
            except Exception as e:
                print(f"Warning: Could not load Isolation Forest model: {e}")
    
    def _prepare_features(self, features: Dict[str, float], age: int, gender: str) -> np.ndarray:
        """
        Prepare feature vector for model input.
        
        Returns: [mean_l, mean_r, std_l, std_r, min_l, min_r, max_l, max_r, age_norm, gender_flag]
        """
        feature_vector = [
            features.get('mean_l', 150.0),
            features.get('mean_r', 150.0),
            features.get('std_l', 10.0),
            features.get('std_r', 10.0),
            features.get('min_l', 140.0),
            features.get('min_r', 140.0),
            features.get('max_l', 160.0),
            features.get('max_r', 160.0),
            age / 120.0,  # Normalize age
            1.0 if gender.upper() == 'F' else 0.0
        ]
        
        return np.array([feature_vector])
    
    def _get_rf_probability(self, X: np.ndarray) -> float:
        """Get Random Forest probability of injury (risky class)."""
        if self.rf_model is None:
            # Fallback: simple rule-based
            mean_l, mean_r = X[0, 0], X[0, 1]
            avg_angle = (mean_l + mean_r) / 2
            
            if avg_angle < 120:
                return 0.8
            elif avg_angle < 140:
                return 0.5
            else:
                return 0.2
        
        try:
            if hasattr(self.rf_model, 'predict_proba'):
                proba = self.rf_model.predict_proba(X)[0]
                # Return probability of risky class (index 1)
                return proba[1] if len(proba) > 1 else proba[0]
            else:
                pred = self.rf_model.predict(X)[0]
                return float(pred)
        except Exception as e:
            print(f"RF prediction error: {e}")
            return 0.5
    
    def _get_isolation_score(self, X: np.ndarray) -> float:
        """
        Get Isolation Forest anomaly score.
        
        Returns normalized score where higher = more anomalous = higher risk
        """
        if self.iso_model is None:
            # Fallback: use feature variance as proxy
            std_l, std_r = X[0, 2], X[0, 3]
            avg_std = (std_l + std_r) / 2
            return min(1.0, avg_std / 25.0)
        
        try:
            # Isolation Forest returns: -1 for outliers, 1 for inliers
            prediction = self.iso_model.predict(X)[0]
            
            # Get anomaly score (lower is more anomalous)
            score = self.iso_model.score_samples(X)[0]
            
            # Normalize to [0, 1] where 1 is high risk
            # Typical scores range from -0.5 to 0.5
            normalized = (0.5 - score) / 1.0
            normalized = min(1.0, max(0.0, normalized))
            
            return normalized
        except Exception as e:
            print(f"Isolation Forest error: {e}")
            return 0.5
    
    def predict_risk(
        self, 
        features: Dict[str, float],
        sport: str = 'general',
        age: int = 25,
        gender: str = 'M'
    ) -> Dict[str, any]:
        """
        Predict injury risk using BRG-Fusion algorithm.
        
        Args:
            features: Pose features (mean_l, mean_r, std_l, std_r, etc.)
            sport: Sport type for sport-specific adjustments
            age: Athlete age
            gender: Athlete gender ('M' or 'F')
        
        Returns:
            Dictionary containing:
            - risk_score: Final risk score [0, 1]
            - risk_level: 'SAFE', 'MEDIUM', or 'HIGH'
            - bri: Biomechanical Risk Index
            - rf_prob: Random Forest probability
            - iso_score: Isolation Forest anomaly score
            - advice: Personalized recommendations
        """
        # Initialize BRI calculator for this sport
        self.bri_calculator = BiomechanicalRiskIndex(sport=sport)
        
        # Step 1: Compute Biomechanical Risk Index (BRI)
        bri = self.bri_calculator.compute_bri(features)
        
        # Step 2: Prepare features for models
        X = self._prepare_features(features, age, gender)
        
        # Step 3: Get predictions from both models
        p_rf = self._get_rf_probability(X)
        a_iso = self._get_isolation_score(X)
        
        # Step 4: Adaptive Fusion using BRI
        # BRI guides the weight between supervised and unsupervised
        # High BRI → Trust biomechanics more (RF)
        # Low BRI → Look for anomalies more (Isolation Forest)
        bri_norm = bri
        base_risk = bri_norm * p_rf + (1 - bri_norm) * a_iso
        
        # Step 5: Apply demographic adjustments
        final_risk = self.demo_adjuster.apply_adjustments(base_risk, age, gender, sport)
        
        # Step 6: Classify risk level
        if final_risk < 0.4:
            risk_level = 'SAFE'
        elif final_risk < 0.7:
            risk_level = 'MEDIUM'
        else:
            risk_level = 'HIGH'
        
        # Step 7: Generate advice
        advice = self._generate_advice(final_risk, features, sport, age, gender, bri)
        
        return {
            'risk_score': float(final_risk),
            'risk_level': risk_level,
            'bri': float(bri),
            'rf_prob': float(p_rf),
            'iso_score': float(a_iso),
            'advice': advice,
            'confidence': float(abs(final_risk - 0.5) * 2)  # 0 at 0.5, 1 at extremes
        }
    
    def _generate_advice(
        self,
        risk_score: float,
        features: Dict[str, float],
        sport: str,
        age: int,
        gender: str,
        bri: float
    ) -> str:
        """Generate personalized injury prevention advice."""
        advice_parts = []
        
        # Risk level specific advice
        if risk_score >= 0.7:
            advice_parts.append("⚠️ HIGH RISK: Immediate intervention recommended")
            advice_parts.append("Consider consulting a sports medicine specialist")
        elif risk_score >= 0.4:
            advice_parts.append("⚡ MODERATE RISK: Enhanced monitoring needed")
            advice_parts.append("Focus on proper form and technique")
        else:
            advice_parts.append("✅ LOW RISK: Continue current protocols")
            advice_parts.append("Maintain good movement patterns")
        
        # BRI-specific advice
        if bri > 0.6:
            mean_l = features.get('mean_l', 150)
            mean_r = features.get('mean_r', 150)
            
            if mean_l < 120 or mean_r < 120:
                advice_parts.append("Deep knee flexion detected - strengthen quadriceps and hamstrings")
            
            if abs(mean_l - mean_r) > 15:
                advice_parts.append("Significant asymmetry - address imbalances through targeted exercises")
            
            if features.get('std_l', 0) > 20 or features.get('std_r', 0) > 20:
                advice_parts.append("High movement variability - work on stability and control")
        
        # Age-specific advice
        if age > 35:
            advice_parts.append("🕐 Extended warm-up periods recommended for age group")
        elif age < 20:
            advice_parts.append("Focus on proper movement patterns during development phase")
        
        # Gender-specific advice
        if gender.upper() == 'F':
            advice_parts.append("🏃‍♀️ Prioritize ACL injury prevention exercises (plyometrics, strength training)")
        
        # Sport-specific advice
        sport_advice = {
            'football': 'Practice cutting and pivoting drills with proper mechanics',
            'rugby': 'Focus on contact preparation and landing mechanics',
            'basketball': 'Work on jump landing technique and lateral movement control',
            'soccer': 'Emphasize deceleration and change-of-direction training'
        }
        
        if sport.lower() in sport_advice:
            advice_parts.append(f"Sport-specific: {sport_advice[sport.lower()]}")
        
        return " | ".join(advice_parts)


# Convenience function for easy import
def predict_injury_risk(
    features: Dict[str, float],
    sport: str = 'general',
    age: int = 25,
    gender: str = 'M',
    models_dir: Path = None
) -> Dict[str, any]:
    """
    Convenience function for injury risk prediction.
    
    Returns comprehensive risk assessment using BRG-Fusion algorithm.
    """
    classifier = BRGFusionClassifier(models_dir=models_dir)
    return classifier.predict_risk(features, sport, age, gender)
