Athlete Injury Predictor – Multi-person Analysis (YOLO)

This project analyzes athlete videos to estimate injury risk from pose features. It now supports multi-person detection using YOLO with a lightweight tracker for persistent IDs.

1) Environment
	 - Base deps are in `requirements.txt` (cv2, mediapipe via pip install mediapipe if missing, pandas, sklearn, etc.).
	 - Optional YOLO extras (CPU):
		 - `requirements.yolo.txt` installs `ultralytics` and CPU wheels for PyTorch/torchvision.

	 Install YOLO extras (optional):
	 - Windows PowerShell:
		 .\venv_mp\Scripts\pip.exe install -r .\requirements.yolo.txt

	 If you skip this, the pipeline falls back to OpenCV HOG person detector (works, but less accurate).

2) Multi-person CLI
	 - Run detection → tracking → per-person pose → risk, and write per-track CSV:
		 .\venv_mp\Scripts\python.exe .\src\multi_person_analyze.py --video "data\uploads\your_clip.mp4" --movement rugby --age 25 --gender M
	 - Output: `results\multi_person_<video>.csv`

3) FastAPI endpoints
	 - Start: .\venv_mp\Scripts\uvicorn.exe src.fastapi_app:app --host 0.0.0.0 --port 8000 --reload
	 - Single-person: POST /api/analyze (existing UI upload form)
	 - Multi-person: POST /api/multi-analyze
		 form fields: video (file), movement, athlete_id, force_age, force_gender, step, max_frames
		 returns: { ok, source, tracks: [...], csv }

4) Notes
	 - Without YOLO installed, the multi-person pipeline uses HOG detector automatically.
	 - Supervised model (`models/pose_model.pkl`) used if present; otherwise IsolationForest fallback (`models/isoforest_global.pkl`).
	 - For better tracking stability, consider upgrading to ByteTrack/DeepSORT later.

