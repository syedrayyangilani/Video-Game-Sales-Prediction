from pathlib import Path
from typing import Optional
import json
import numpy as np
import pandas as pd
import joblib
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_PATH = ROOT / "models" / "sales_model.joblib"
METRICS_PATH = ROOT / "models" / "metrics.json"

app = FastAPI(title="Video Game Global Sales Predictor", version="1.0.0")
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_credentials=False,
    allow_methods=["*"], allow_headers=["*"]
)

artifact = None
if ARTIFACT_PATH.exists():
    artifact = joblib.load(ARTIFACT_PATH)

class GameInput(BaseModel):
    platform: str = Field(..., min_length=1, max_length=30)
    year: Optional[float] = Field(default=None, ge=1970, le=2035)
    genre: str = Field(..., min_length=1, max_length=50)
    publisher: str = Field(..., min_length=1, max_length=120)

def require_model():
    if artifact is None:
        raise HTTPException(status_code=503, detail="Model not found. Run: python backend/train_model.py")
    return artifact

def predict_one(payload):
    model = require_model()
    frame = pd.DataFrame([{
        "Platform": payload["platform"].strip(),
        "Year": payload.get("year"),
        "Genre": payload["genre"].strip(),
        "Publisher": payload["publisher"].strip()
    }])
    log_value = float(model["pipeline"].predict(frame)[0])
    return max(float(np.expm1(log_value)), 0.0)

@app.get("/api/health")
def health():
    return {"status": "ok", "model_ready": artifact is not None}

@app.get("/api/options")
def options():
    data_path = ROOT / "data" / "vgsales.csv"
    if not data_path.exists():
        return {"platforms": [], "genres": [], "publishers": []}
    df = pd.read_csv(data_path, usecols=["Platform", "Genre", "Publisher"])
    return {
        "platforms": sorted(df["Platform"].dropna().astype(str).unique().tolist()),
        "genres": sorted(df["Genre"].dropna().astype(str).unique().tolist()),
        "publishers": sorted(df["Publisher"].dropna().astype(str).unique().tolist())
    }

@app.get("/api/metrics")
def metrics():
    if not METRICS_PATH.exists():
        raise HTTPException(status_code=404, detail="Metrics not generated yet.")
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))

@app.post("/api/predict")
def predict(payload: GameInput):
    value = predict_one(payload.model_dump())
    model = require_model()
    return {
        "predicted_global_sales_millions": round(value, 3),
        "model": model["model_name"],
        "unit": "million units",
        "warning": "This is a historical-data estimate, not a guarantee of actual future sales."
    }

@app.post("/api/predict-batch")
def predict_batch(payload: list[GameInput]):
    if not payload:
        raise HTTPException(status_code=400, detail="Provide at least one game.")
    if len(payload) > 100:
        raise HTTPException(status_code=400, detail="Maximum batch size is 100.")
    results = []
    for item in payload:
        row = item.model_dump()
        results.append({
            **row,
            "predicted_global_sales_millions": round(predict_one(row), 3)
        })
    return {"count": len(results), "predictions": results}

FRONTEND = ROOT / "frontend"
app.mount("/static", StaticFiles(directory=FRONTEND), name="static")

@app.get("/")
def home():
    return FileResponse(FRONTEND / "index.html")
