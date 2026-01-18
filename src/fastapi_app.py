from pathlib import Path
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

# Project paths
BASE_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = BASE_DIR / "src"
LOG_FILE = BASE_DIR / "results" / "predictions_log.csv"
TEMPLATES_DIR = SRC_DIR / "templates"
STATIC_DIR = SRC_DIR / "static"

# FastAPI app
app = FastAPI(title="Athlete Injury Predictor")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

SPORTS = ["skydiving", "water-diving", "football", "rugby", "pickleball"]

@app.get("/health")
def health():
    return {"ok": True}



@app.get("/", response_class=HTMLResponse)@app.get("/", response_class=HTMLResponse)

def index(request: Request):def index(request: Request):

    return templates.TemplateResponse("index.html", {"request": request, "sports": SPORTS})    return templates.TemplateResponse("index.html", {"request": request, "sports": SPORTS})



@app.get("/api/log")@app.get("/api/log")

def get_log():def get_log():

    try:    try:

        if not LOG_FILE.exists():        if not LOG_FILE.exists():

            return {"rows": [], "athletes": [], "movements": [], "total": 0}            return {"rows": [], "athletes": [], "movements": [], "total": 0}

                

        df = pd.read_csv(LOG_FILE)        df = pd.read_csv(LOG_FILE)

        rows = df.to_dict(orient="records")        rows = df.to_dict(orient="records")

                

        return {        return {

            "rows": rows,             "rows": rows, 

            "athletes": ["athlete_01", "athlete_02"],             "athletes": ["athlete_01", "athlete_02"], 

            "movements": ["football", "rugby"],            "movements": ["football", "rugby"],

            "total": len(rows)            "total": len(rows)

        }        }

    except Exception as e:    except Exception as e:

        return {"error": str(e), "rows": [], "athletes": [], "movements": [], "total": 0}        return {"error": str(e), "rows": [], "athletes": [], "movements": [], "total": 0}

@app.post("/api/analyze")
async def analyze(
    request: Request,
    video: UploadFile = File(...),
    movement: str = Form("football"),
    reps: int = Form(20),
    athlete_id: str = Form("athlete_01"),
    age: int = Form(25),
    gender: str = Form("M"),
    step: int = Form(3),
    max_frames: int = Form(1200),
    force_age: Optional[int] = Form(None),
    force_gender: Optional[str] = Form(None)
):
    if movement not in SPORTS:
        return JSONResponse({"error": f"Unsupported movement '{movement}'"}, status_code=400)

    # Save upload first
    ext = Path(video.filename).suffix.lower() or ".mp4"
    save_path = UPLOAD_DIR / f"{uuid.uuid4().hex}{ext}"
    content = await video.read()
    with open(save_path, "wb") as f:
        f.write(content)

    # Use simple MediaPipe analysis
    try:
        from simple_mediapipe_analyzer import analyze_video
        
        # Run analysis
        analysis_result = analyze_video(
            video_path=str(save_path),
            age=force_age or age,
            gender=force_gender or gender,
            movement=movement
        )
        
        if analysis_result['success']:
            # Format result for frontend
            result = {
                "is_multi_person": False,
                "track_id": 1,
                "label": analysis_result['prediction'].lower(),
                "risk_score": analysis_result['risk_score'],
                "injury": analysis_result['injury_type'],
                "suggestion": analysis_result['advice'],
                "age": analysis_result['parameters']['age'],
                "gender": analysis_result['parameters']['gender'],
                "angles": {
                    "left_mean": analysis_result['features']['left_knee_mean'],
                    "right_mean": analysis_result['features']['right_knee_mean'],
                    "left_std": analysis_result['features']['left_knee_std'],
                    "right_std": analysis_result['features']['right_knee_std'],
                },
                "frames_analyzed": analysis_result['features']['frames_analyzed']
            }
            
            # Log result with proper format matching existing CSV
            now = dt.datetime.now().isoformat(timespec="seconds")
            log_row = {
                "timestamp": now,
                "athlete_id": athlete_id,
                "source": Path(save_path).name,
                "movement": movement,
                "age": result["age"],
                "gender": result["gender"],
                "reps": reps,
                "prediction": result["label"],
                "risk_score": result["risk_score"],
                "injury": result["injury"],
                "suggestion": result["suggestion"],
                "left_mean": result["angles"]["left_mean"],
                "right_mean": result["angles"]["right_mean"],
                "left_std": result["angles"]["left_std"],
                "right_std": result["angles"]["right_std"]
            }
            append_to_log(LOG_FILE, log_row)
            
            return JSONResponse({
                "result": result,
                "multi_person_data": None
            })
        else:
            return JSONResponse({"error": analysis_result.get('error', 'Analysis failed')}, status_code=500)
            
    except Exception as e:
        return JSONResponse({"error": f"MediaPipe analysis failed: {str(e)}"}, status_code=500)

@app.post("/api/multi-analyze")
async def multi_analyze(
    request: Request,
    video: UploadFile = File(...),
    movement: str = Form("football"),
    athlete_id: str = Form("athlete_01"),
    force_age: Optional[int] = Form(None),
    force_gender: Optional[str] = Form(None),
    step: int = Form(3),
    max_frames: int = Form(1200),
):
    if run_multi_person is None:
        return JSONResponse({"error": "Multi-person module not available."}, status_code=500)
    if movement not in SPORTS:
        return JSONResponse({"error": f"Unsupported movement '{movement}'"}, status_code=400)

    # Save upload first
    ext = Path(video.filename).suffix.lower() or ".mp4"
    save_path = UPLOAD_DIR / f"{uuid.uuid4().hex}{ext}"
    content = await video.read()
    with open(save_path, "wb") as f:
        f.write(content)

    # Run multi-person pipeline
    try:
        out_csv = run_multi_person(
            video_path=save_path,
            movement=movement,
            age=force_age,
            gender=(force_gender if (force_gender and force_gender.strip()) else None),
            step=int(step),
            max_frames=int(max_frames),
        )
    except Exception as e:
        return JSONResponse({"error": f"Multi-person analysis failed: {e}"}, status_code=500)

    # Load tracks
    try:
        df = pd.read_csv(out_csv)
    except Exception as e:
        return JSONResponse({"error": f"Could not read output CSV: {e}"}, status_code=500)

    tracks = df.to_dict(orient="records")
    return {"ok": True, "source": Path(save_path).name, "tracks": tracks, "csv": str(out_csv)}

@app.get("/api/log")
def get_log():
    try:
        df = safe_read_log(LOG_FILE)
        if df.empty:
            return {"rows": [], "athletes": [], "movements": [], "error": "No data"}
        
        # Ensure required columns exist
        required_cols = ["timestamp", "athlete_id", "movement", "prediction", "risk_score"]
        for c in required_cols:
            if c not in df.columns:
                df[c] = pd.NA

        # Clean the data
        if 'timestamp' in df.columns:
            df = df.dropna(subset=['timestamp'])  # Remove rows without timestamp
            # Normalize timestamp to string for front-end
            try:
                df['timestamp'] = df['timestamp'].astype(str)
            except Exception:
                pass
        # Sort if possible
        try:
            df = df.sort_values("timestamp").reset_index(drop=True)
        except Exception:
            df = df.reset_index(drop=True)
        
        # Make JSON-safe: replace NaN/NaT with None
        df = df.where(pd.notnull(df), None)
        
        # Convert to records
        rows = df.to_dict(orient="records")
        
        # Get unique values
        athletes_series = df["athlete_id"] if "athlete_id" in df.columns else pd.Series([], dtype=object)
        movements_series = df["movement"] if "movement" in df.columns else pd.Series([], dtype=object)
        athletes = sorted([str(a) for a in athletes_series.dropna().unique() if str(a).strip() != ""])
        movements = sorted([str(m) for m in movements_series.dropna().unique() if str(m).strip() != ""])
        
        return {
            "rows": rows, 
            "athletes": athletes, 
            "movements": movements,
            "total": len(rows)
        }
    except Exception as e:
        return {"error": str(e), "rows": [], "athletes": [], "movements": []}

@app.post("/api/repair-log")
def repair_log():
    df = safe_read_log(LOG_FILE)
    if df.empty:
        return {"ok": True, "rows": 0}
    df.to_csv(LOG_FILE, index=False, quoting=csv.QUOTE_ALL)
    return {"ok": True, "rows": len(df)}