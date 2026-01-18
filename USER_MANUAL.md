# 🏃 Athlete Injury Predictor - User Manual

## Complete Setup & Usage Guide for First-Time Users

---

## 📋 Table of Contents

1. [Project Overview](#-project-overview)
2. [What's Inside the ZIP File](#-whats-inside-the-zip-file)
3. [System Requirements](#-system-requirements)
4. [Installation Guide](#-installation-guide)
5. [Running the Project](#-running-the-project)
6. [Using the Application](#-using-the-application)
7. [Features Explained](#-features-explained)
8. [Troubleshooting](#-troubleshooting)
9. [FAQ](#-faq)

---

## 🎯 Project Overview

**Athlete Injury Predictor** is an AI-powered system that analyzes sports videos in real-time to predict injury risk for athletes. It uses computer vision and machine learning to:

- **Detect athletes** in video frames using YOLO object detection
- **Track body pose** using MediaPipe pose estimation
- **Calculate Biomechanical Risk Index (BRI)** from knee angles
- **Predict injury risk** (Safe/Risky) with confidence scores
- **Provide personalized suggestions** to prevent injuries

### Supported Sports
- ⚽ Football/Soccer
- 🏈 Rugby
- 🏸 Pickleball
- 🪂 Skydiving
- 🏊 Water Diving

### Two Analysis Modes
1. **Single-Player Mode** - Track and analyze one athlete
2. **Multi-Player Mode** - Track multiple athletes simultaneously with unique IDs

---

## 📦 What's Inside the ZIP File

```
athlete-injury-predictor/
│
├── 📁 src/                      # Source code files
│   ├── simple_fastapi_app.py    # Main FastAPI server
│   ├── multi_player_realtime.py # Multi-player tracking module
│   ├── templates/index.html     # Web interface
│   └── static/style.css         # Styling
│
├── 📁 data/                     # Dataset folder
│   ├── videos/                  # Sport videos organized by category
│   │   ├── football/
│   │   ├── rugby/
│   │   ├── pickleball/
│   │   ├── skydiving/
│   │   └── water-diving/
│   ├── labels.csv               # Ground truth labels
│   └── pose_features.csv        # Extracted pose features
│
├── 📁 models/                   # Pre-trained ML models
│   ├── pose_model.pkl           # Supervised injury prediction model
│   └── isoforest_global.pkl     # Unsupervised fallback model
│
├── 📁 results/                  # Analysis output CSVs
│
├── 📄 yolov8n.pt               # YOLO model weights (person detection)
├── 📄 requirements.txt          # Main Python dependencies
├── 📄 requirements.yolo.txt     # Optional YOLO dependencies
└── 📄 USER_MANUAL.md           # This guide
```

---

## 💻 System Requirements

### Minimum Requirements
| Component | Requirement |
|-----------|-------------|
| **OS** | Windows 10/11, macOS 10.14+, Ubuntu 18.04+ |
| **Python** | Version 3.9, 3.10, 3.11, or 3.12 |
| **RAM** | 8 GB minimum (16 GB recommended) |
| **Storage** | 2 GB free space |
| **Webcam** | Required for real-time analysis |
| **Browser** | Chrome, Firefox, or Edge (latest version) |

### Recommended for Better Performance
- **GPU**: NVIDIA GPU with CUDA support (optional, for faster processing)
- **CPU**: Intel i5/AMD Ryzen 5 or better
- **RAM**: 16 GB

---

## 🔧 Installation Guide

### Step 1: Install Python

1. Download Python from [python.org](https://www.python.org/downloads/)
2. **Important**: Check ✅ "Add Python to PATH" during installation
3. Verify installation:
   ```bash
   python --version
   ```
   Should show: `Python 3.10.x` (or your version)

### Step 2: Extract the ZIP File

1. Download the ZIP file from Google Drive
2. Right-click → "Extract All"
3. Choose a location (e.g., `C:\Projects\athlete-injury-predictor`)

### Step 3: Open Terminal/Command Prompt

**Windows:**
- Press `Win + R`, type `cmd`, press Enter
- Or search "PowerShell" in Start menu

**macOS/Linux:**
- Open Terminal application

### Step 4: Navigate to Project Folder

```bash
cd C:\path\to\athlete-injury-predictor
```

Replace `C:\path\to\` with your actual extraction path.

### Step 5: Create Virtual Environment (Recommended)

```bash
# Create virtual environment
python -m venv venv

# Activate it (Windows)
venv\Scripts\activate

# Activate it (macOS/Linux)
source venv/bin/activate
```

You should see `(venv)` at the start of your command line.

### Step 6: Install Dependencies

```bash
# Install main requirements
pip install -r requirements.txt

# Install YOLO requirements (recommended for better detection)
pip install -r requirements.yolo.txt
```

**⏱️ This may take 5-10 minutes depending on your internet speed.**

### Step 7: Verify Installation

```bash
python -c "import cv2; import mediapipe; import fastapi; print('All dependencies installed successfully!')"
```

---

## 🚀 Running the Project

### Start the Server

```bash
# Make sure you're in the project folder and venv is activated
python -m uvicorn src.simple_fastapi_app:app --reload --host 127.0.0.1 --port 8000
```

### Expected Output:
```
INFO:     Uvicorn running on http://127.0.0.1:8000 (Press CTRL+C to quit)
INFO:     Started reloader process
INFO:     Started server process
INFO:     Waiting for application startup.
INFO:     Application startup complete.
```

### Access the Application

1. Open your web browser
2. Go to: **http://127.0.0.1:8000**
3. The web interface will load automatically

### Stop the Server

Press `Ctrl + C` in the terminal to stop the server.

---

## 📱 Using the Application

### Single-Player Mode (Default)

1. **Allow Webcam Access**: Click "Allow" when browser asks for camera permission
2. **Select Sport**: Choose your sport from dropdown (Football, Rugby, etc.)
3. **Enter Details**: 
   - Age (years)
   - Gender (M/F)
4. **Click "Start Analysis"**
5. **View Results**:
   - Live video with pose skeleton overlay
   - Risk prediction (Safe ✅ / Risky ⚠️)
   - Confidence percentage
   - Personalized suggestions

### Multi-Player Mode

1. Click **"Multi-Player Mode"** toggle button
2. Multiple athletes will be detected and tracked
3. Each player gets:
   - Unique colored bounding box
   - Individual Track ID
   - Separate risk prediction
   - Personal suggestions

### Upload Video (Alternative)

1. Instead of webcam, click **"Upload Video"**
2. Select a video file (.mp4, .avi, .mov)
3. Analysis will run on the uploaded video

---

## ⚙️ Features Explained

### 1. YOLO Person Detection
- Detects all people in the video frame
- Confidence threshold: 75%
- Filters out false positives automatically

### 2. MediaPipe Pose Estimation
- Tracks 33 body landmarks
- Calculates knee angles (left & right)
- Real-time skeleton visualization

### 3. Biomechanical Risk Index (BRI)
Formula:
```
BRI = 0.3 × (180 - left_knee_angle) + 
      0.3 × (180 - right_knee_angle) + 
      0.2 × angle_asymmetry + 
      0.2 × temporal_variance
```

### 4. Risk Prediction Model
- **Primary**: Supervised model (Random Forest)
- **Fallback**: Isolation Forest (unsupervised)
- **Heuristic**: Rule-based backup

### 5. Personalized Suggestions
Based on detected issues:
- Knee flexion warnings
- Asymmetry corrections
- Sport-specific advice

---

## 🔍 Troubleshooting

### Issue: "Module not found" Error
```bash
# Reinstall dependencies
pip install -r requirements.txt --force-reinstall
```

### Issue: Webcam Not Working
1. Check if another app is using the webcam
2. Try a different browser
3. Check browser permissions (Settings → Privacy → Camera)

### Issue: Server Won't Start
```bash
# Check if port 8000 is in use
# Windows:
netstat -ano | findstr :8000

# Kill the process using that port or use different port:
python -m uvicorn src.simple_fastapi_app:app --port 8001
```

### Issue: Slow Performance
1. Close other applications
2. Use lower resolution video
3. Install YOLO requirements for GPU acceleration

### Issue: "No module named 'ultralytics'"
```bash
pip install -r requirements.yolo.txt
```

### Issue: YOLO Model Not Found
Make sure `yolov8n.pt` file exists in the project root folder.

---

## ❓ FAQ

**Q: Do I need a GPU?**
A: No, the project works on CPU. GPU just makes it faster.

**Q: Can I use my own videos?**
A: Yes! Upload any .mp4 video through the web interface.

**Q: What sports are supported?**
A: Football, Rugby, Pickleball, Skydiving, and Water Diving.

**Q: How accurate is the prediction?**
A: The model achieves ~85-90% accuracy on our test dataset.

**Q: Can I add more sports?**
A: Yes, by adding training data and retraining the model.

**Q: Why is multi-player detection slower?**
A: It processes each detected person separately, requiring more computation.

---

## 📞 Quick Reference Commands

| Action | Command |
|--------|---------|
| Activate venv (Windows) | `venv\Scripts\activate` |
| Activate venv (Mac/Linux) | `source venv/bin/activate` |
| Install dependencies | `pip install -r requirements.txt` |
| Start server | `python -m uvicorn src.simple_fastapi_app:app --reload --port 8000` |
| Access app | Open browser → `http://127.0.0.1:8000` |
| Stop server | Press `Ctrl + C` |
| Deactivate venv | `deactivate` |

---

## 📊 Dependencies List

### Core Dependencies
| Package | Version | Purpose |
|---------|---------|---------|
| Python | 3.9-3.12 | Programming language |
| OpenCV | 4.9.0 | Video processing |
| MediaPipe | 0.10.14 | Pose estimation |
| FastAPI | 0.115.6 | Web server |
| Uvicorn | 0.32.0 | ASGI server |
| NumPy | 1.26.4 | Numerical computing |
| Pandas | 2.3.1 | Data manipulation |
| scikit-learn | 1.4.2 | Machine learning |

### Optional (YOLO)
| Package | Version | Purpose |
|---------|---------|---------|
| Ultralytics | 8.3.65 | YOLO detection |
| PyTorch | 2.3.1 | Deep learning |
| TorchVision | 0.18.1 | Vision utilities |

---

## 🎓 For Academic/Research Use

This project is part of research on AI-based sports injury prediction. If you use this in your work, please cite appropriately.

### Key Algorithms Used:
- YOLOv8 (Object Detection)
- MediaPipe Pose (Pose Estimation)
- IOU Tracker (Multi-Object Tracking)
- Random Forest (Classification)
- Isolation Forest (Anomaly Detection)

---

**Last Updated**: December 2024

**Version**: 2.0 (Multi-Player Support)

---

*For any issues or questions, please refer to the troubleshooting section or contact the development team.*
