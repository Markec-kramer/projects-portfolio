# app/main.py
import os
import json
import joblib
import numpy as np
from fastapi import FastAPI, HTTPException

from tensorflow.keras.models import load_model

from app.schemas import PredictRequest, PredictionResponse

from app.feature_engineering import create_features_from_records

app = FastAPI(title="PM10 Prediction API")

ARTIFACT_DIR = os.getenv("ARTIFACT_DIR", "artifacts")

model = None
scalerX = None
scalerY = None

metadata = None

@app.get("/")
def root():
    return {"status": "ok", "docs": "/docs"}


@app.on_event("startup")
def startup():
    global model, scalerX, scalerY, metadata

    metadata_pot = os.path.join(ARTIFACT_DIR, "metadata.json")
    model_pot = os.path.join(ARTIFACT_DIR, "pm10_model.keras")
    scaler_pot = os.path.join(ARTIFACT_DIR, "x_scaler.pkl")
    y_scaler_pot = os.path.join(ARTIFACT_DIR, "y_scaler.pkl")

    if not os.path.exists(y_scaler_pot):
        raise RuntimeError(f"Ne najdem {y_scaler_pot}")
    scalerY = joblib.load(y_scaler_pot)

    if not os.path.exists(metadata_pot):
        raise RuntimeError(f"Ne najdem {metadata_pot}")
    if not os.path.exists(model_pot):
        raise RuntimeError(f"Ne najdem {model_pot}")
    if not os.path.exists(scaler_pot):
        raise RuntimeError(f"Ne najdem {scaler_pot}")

    with open(metadata_pot, "r") as f:
        metadata = json.load(f)

    model = load_model(model_pot)
    model.summary()
    scalerX = joblib.load(scaler_pot)

    print("ARTIFACT_DIR =", ARTIFACT_DIR)
    print("Loading model from:", model_pot)
    print("Loading x_scaler from:", scaler_pot)
    print("Loading y_scaler from:", y_scaler_pot)
    print("Loading metadata from:", metadata_pot)
    print("Metadata:", metadata)



@app.post("/predict", response_model=PredictionResponse)
def predict(req: PredictRequest):
    try:
        cas_stolp = metadata["time_column"]         # npr. "datetime"
        okno_size = int(metadata["window_size"]) # 24
        feature_columns = metadata["feature_columns"]

        #  feature engineering  zadnje okno
        _, X_last = create_features_from_records(
            records=req.records,
            time_col=cas_stolp,
            window_size=okno_size,
            feature_columns=feature_columns,
        )  # (1, window, features)

        # scaler rabi 2D
        vhod2d = X_last.reshape(-1, X_last.shape[2])  # (window, features)
        vhod2d_scaled = scalerX.transform(vhod2d)
        X_scaled = vhod2d_scaled.reshape(1, okno_size, X_last.shape[2])

        # predict
        napoved = model.predict(X_scaled, verbose=0)
        y_scaled = float(napoved.reshape(-1)[0])
        y = float(scalerY.inverse_transform([[y_scaled]])[0][0])
        return {"prediction": y}


    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
