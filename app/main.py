"""API de prédiction du prix d'un diamant.

Lancement local : uvicorn app.main:app --reload
Documentation interactive : http://localhost:8000/docs
"""
import os
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

MODEL_PATH = os.environ.get("MODEL_PATH", "models/model.pkl")

# Chargé UNE seule fois au démarrage (pas à chaque requête)
model = joblib.load(MODEL_PATH)

app = FastAPI(title="API prix des diamants")


class Diamond(BaseModel):
    carat: float = Field(gt=0, le=6, examples=[0.7])
    cut: Literal["Fair", "Good", "Very Good", "Premium", "Ideal"]
    color: Literal["J", "I", "H", "G", "F", "E", "D"]
    clarity: Literal["I1", "SI2", "SI1", "VS2", "VS1", "VVS2", "VVS1", "IF"]
    volume: float = Field(gt=0, examples=[115.0], description="x * y * z en mm3")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(d: Diamond):
    # mêmes noms de colonnes que lors de l'entraînement
    df = pd.DataFrame([d.model_dump()])
    price = float(model.predict(df)[0])
    return {"price_usd": round(price, 2)}
