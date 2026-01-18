# 🏃 Athlete Injury Risk Prediction Using BRG-Fusion Ensemble

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-green.svg)](https://fastapi.tiangolo.com)
[![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10.14-orange.svg)](https://mediapipe.dev)
[![YOLO](https://img.shields.io/badge/YOLOv8-Ultralytics-red.svg)](https://ultralytics.com)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **AI-powered real-time sports injury prediction system using computer vision and biomechanical analysis**

![Demo](https://img.shields.io/badge/Status-Active-brightgreen)

---

## 📋 Problem Statement

Athletic injuries, particularly in **non-linear multi-directional sports** like football, rugby, basketball, and pickleball, represent a critical challenge in sports medicine. These sports involve:

- **Rapid directional changes** that stress joints asymmetrically
- **Multi-planar movements** requiring complex biomechanical analysis
- **High variability** in movement patterns across different athletes and sports
- **Demographic risk factors** (age, gender) affecting injury susceptibility

Traditional injury prediction models struggle because:
1. **Biomechanical complexity** - Standard ML models (Random Forest, Isolation Forest) don't explicitly account for biomechanical principles
2. **Sport-specific patterns** - Each sport has different "safe zones" for joint angles
3. **Individual variability** - Age and gender significantly affect injury risk (e.g., females have 2-8x higher ACL injury rates)
4. **Model uncertainty** - Single models may over/under-estimate risk without domain knowledge integration

## Our Solution: BRG-Fusion

**Biomechanical Risk-Guided Fusion Ensemble (BRG-Fusion)** is a novel hybrid approach that combines:
- **Machine learning** (Random Forest, Isolation Forest)
- **Biomechanical domain knowledge** (joint angles, asymmetry, variability)
- **Sport-specific safe ranges** (football, rugby, basketball, etc.)
- **Demographic adjustments** (age, gender/ACL risk)

### Key Innovations

1. **Biomechanical Risk Index (BRI)** - Custom metric quantifying injury risk from pose kinematics
2. **Adaptive fusion weights** - BRI dynamically adjusts model contributions (not fixed weights)
3. **Domain integration** - Sport-specific angle ranges and demographic factors explicitly encoded
4. **Explainable predictions** - Provides BRI, RF probability, Isolation score, and advice

## What is Our Contribution?

### 1. Custom Biomechanical Risk Index (BRI)

We developed a novel formula that quantifies injury risk from joint kinematics:

```
BRI = α·(Angle Deviation) + β·(Asymmetry) + γ·(Variability)
```

Where:
- **Angle Deviation** = How far joint angles deviate from sport-specific safe ranges
- **Asymmetry** = Left-right imbalance in mean angles
- **Variability** = Movement inconsistency (standard deviation)
- **Weights**: α=0.5, β=0.3, γ=0.2 (empirically tuned)

**Sport-Specific Safe Ranges** (examples):
- Football: 120° - 165° (knee flexion during cuts/tackles)
- Basketball: 125° - 170° (jumps, pivots)
- Rugby: 115° - 165° (lower angles for scrums)

### 2. Adaptive Fusion Mechanism

Unlike fixed ensemble weights, BRG-Fusion uses **biomechanical guidance** to adjust model contributions:

```
Final Risk Score = BRI_norm · P_rf + (1 - BRI_norm) · A_iso
```

Where:
- `BRI_norm` = Normalized Biomechanical Risk Index (0-1)
- `P_rf` = Random Forest probability of injury
- `A_iso` = Isolation Forest anomaly score

**Logic**: When BRI is high (biomechanically risky), trust Random Forest more. When BRI is low but Isolation Forest detects anomalies, trust anomaly detection.

### 3. Demographic Risk Adjusters

We integrate evidence-based demographic factors:

**Age Adjustment**:
```
age_factor = 1.0 + 0.01·(age - 20)   if age > 20
            = 1.0                      otherwise
```

**Gender/ACL Risk**:
```
gender_factor = 1.15  if female (2-8x higher ACL risk)
              = 1.0   otherwise
```

**Final Risk**:
```
Adjusted_Risk = base_risk · age_factor · gender_factor
```

### 4. Explainable Outputs

Every prediction provides:
- **Risk Score** (0-100%)
- **Risk Level** (SAFE < 40%, MEDIUM 40-70%, HIGH > 70%)
- **BRI** (biomechanical justification)
- **RF Probability** (supervised model)
- **Isolation Score** (anomaly detection)
- **Personalized Advice** (sport-specific recommendations)

## System Architecture

```
Video Upload
    ↓
YOLO Detection (multi-person)
    ↓
MediaPipe Pose Estimation
    ↓
Feature Extraction (knee angles)
    ↓
BRG-Fusion Algorithm
    ├─→ Biomechanical Risk Index
    ├─→ Random Forest Prediction
    ├─→ Isolation Forest Score
    └─→ Adaptive Fusion
    ↓
Risk Score + Advice
```

## Tech Stack

- **Backend**: FastAPI + Python 3.10
- **Computer Vision**: MediaPipe (pose), Ultralytics YOLO (detection)
- **ML Models**: Scikit-learn (Random Forest, Isolation Forest)
- **Frontend**: HTML/CSS/JavaScript with WebSocket support
- **Data Processing**: Pandas, NumPy, OpenCV

## Installation

```powershell
# Clone repository
cd athlete-injury-predictor

# Create virtual environment (Python 3.10 required for MediaPipe)
python -m venv venv
.\venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt

# Run server
cd src
python simple_fastapi_app.py
```

Access at: `http://localhost:8000`

## Usage

1. **Upload Video**: Select `.mp4` file of athlete performing sport movements
2. **Configure Settings**:
   - Sport: football, rugby, basketball, pickleball, etc.
   - Age: Athlete's age (affects risk adjustment)
   - Gender: M/F (females get ACL risk adjustment)
3. **Analyze**: Click "🚀 Analyze Video"
4. **View Results**:
   - Risk Level (SAFE/MEDIUM/HIGH) with color coding
   - Risk Score (0-100%)
   - BRI (biomechanical justification)
   - Personalized advice

## Evaluation Metrics

See `METHODOLOGY.md` and `evaluate_models.py` for detailed performance comparison:

| Model | Accuracy | Precision | Recall | F1-Score |
|-------|----------|-----------|--------|----------|
| Random Forest | TBD | TBD | TBD | TBD |
| Isolation Forest | TBD | TBD | TBD | TBD |
| **BRG-Fusion** | **TBD** | **TBD** | **TBD** | **TBD** |

*(Run `python evaluate_models.py` to generate results)*

## Research Contributions Summary

1. **Novel BRI Formula** - Quantifies biomechanical risk from kinematics
2. **Adaptive Fusion** - BRI-guided dynamic model weighting
3. **Domain Integration** - Sport-specific ranges + demographic factors
4. **Explainability** - Transparent predictions with biomechanical justification

## Future Work

- Expand to more joints (hip, ankle, shoulder)
- Multi-joint BRI incorporating full kinetic chain
- Temporal BRI tracking movement quality over time
- Real-time feedback during training sessions
- Integration with wearable sensors (IMU, force plates)

## References

- ACL Injury Risk: Hewett et al. (2005), "Biomechanical Measures of Neuromuscular Control"
- Isolation Forest: Liu et al. (2008), "Isolation Forest"
- MediaPipe Pose: Bazarevsky et al. (2020), "BlazePose"

## 📁 Project Structure

```
athlete-injury-predictor/
├── src/
│   ├── simple_fastapi_app.py    # Main FastAPI server
│   ├── multi_player_realtime.py # Multi-player tracking module
│   ├── templates/index.html     # Web interface
│   └── static/style.css         # Styling
├── data/
│   ├── videos/                  # Sport videos by category
│   ├── labels.csv               # Ground truth labels
│   └── pose_features.csv        # Extracted features
├── models/
│   ├── pose_model.pkl           # Supervised model
│   └── isoforest_global.pkl     # Unsupervised model
├── requirements.txt             # Dependencies
└── yolov8n.pt                   # YOLO weights
```

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 👨‍💻 Author

**Your Name**
- GitHub: [@yourusername](https://github.com/yourusername)
- LinkedIn: [Your Name](https://linkedin.com/in/yourprofile)

---

⭐ **If you found this project helpful, please give it a star!**
