"""API de prédiction du prix d'un diamant.

Lancement local (depuis la racine) : uvicorn app.main:app --reload
Documentation interactive : http://localhost:8000/docs
"""
import os
from typing import Literal

import mlflow
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.prediction_log import log_prediction, set_true_price

MODEL_NAME = "diamonds-price-model"
mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000"))

# Champion chargé UNE seule fois au démarrage
version = mlflow.MlflowClient().get_model_version_by_alias(MODEL_NAME, "champion").version
model = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}/{version}")

app = FastAPI(title="API prix des diamants")


class Diamond(BaseModel):
    carat: float = Field(gt=0, le=6, examples=[0.7])
    cut: Literal["Fair", "Good", "Very Good", "Premium", "Ideal"]
    color: Literal["J", "I", "H", "G", "F", "E", "D"]
    clarity: Literal["I1", "SI2", "SI1", "VS2", "VS1", "VVS2", "VVS1", "IF"]
    volume: float = Field(gt=0, examples=[115.0], description="x * y * z en mm3")


class Feedback(BaseModel):
    id: str
    price: float = Field(gt=0)


@app.get("/health")
def health():
    return {"status": "ok", "model_version": version}


@app.post("/predict")
def predict(d: Diamond):
    features = d.model_dump()
    price = float(model.predict(pd.DataFrame([features]))[0])
    row_id = log_prediction(features, price, version)
    return {"id": row_id, "price_usd": round(price, 2)}


@app.post("/feedback")
def feedback(f: Feedback):
    if not set_true_price(f.id, f.price):
        raise HTTPException(status_code=404, detail="id inconnu")
    return {"status": "ok"}