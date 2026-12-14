from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse

from app.schemas import HouseFeatures, Prediction

ROOT = Path(__file__).resolve().parents[1]
models = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    models["house"] = joblib.load(ROOT / "house_model.pkl")
    yield
    models.clear()


app = FastAPI(title="House Price API", lifespan=lifespan)


@app.get("/")
def home():
    return FileResponse(ROOT / "app/static/index.html")


@app.get("/health")
def health():
    if "house" not in models:
        raise HTTPException(503, "Model unavailable")
    return {"status": "ok", "model_loaded": True}


@app.post("/predict", response_model=Prediction)
def predict(h: HouseFeatures):
    X = np.array([[h.med_inc, h.house_age, h.ave_rooms,
                   h.ave_bedrms, h.population, h.ave_occup,
                   h.latitude, h.longitude]])
    price = models["house"].predict(X)[0] * 100000
    return {"estimated_price": round(float(price), 2)}
