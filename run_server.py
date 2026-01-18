#!/usr/bin/env python3
"""
Direct FastAPI server runner for testing
"""
import sys
from pathlib import Path

# Add src to path
BASE_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = BASE_DIR / "src"
sys.path.append(str(SRC_DIR))

if __name__ == "__main__":
    import uvicorn
    from simple_fastapi_app import app
    
    print("Starting FastAPI server...")
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=False)