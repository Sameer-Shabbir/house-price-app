import os
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse

from app.schemas import HouseFeatures, PredictionResponse

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = Path(os.getenv("MODEL_PATH", BASE_DIR.parent / "model" / "model.joblib"))
STATIC_DIR = BASE_DIR / "static"

state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the model once at startup instead of on every request
    bundle = joblib.load(MODEL_PATH)
    state["model"] = bundle["model"]
    state["features"] = bundle["features"]
    yield
    state.clear()


app = FastAPI(
    title="California House Price API",
    description="Predicts median house value for a California district.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": "model" in state}


@app.post("/predict", response_model=PredictionResponse)
def predict(features: HouseFeatures):
    model = state.get("model")
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    row = pd.DataFrame([features.to_row()], columns=state["features"])
    prediction = float(model.predict(row)[0])

    return PredictionResponse(
        predicted_price=round(prediction * 100_000, 2),
        model=type(model).__name__,
    )
