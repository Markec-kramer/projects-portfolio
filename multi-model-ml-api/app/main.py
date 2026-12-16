import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from app.schemas import *
from app.model_loader import store, load_models
from app.utils import *

app = FastAPI(title="Naloga 7 API")

@app.on_event("startup")
def startup():
    load_models()

@app.post("/predict/naloga4", response_model=PredictionResponse)
def predict_naloga4(req: Naloga4Request):
    try:
        # sestavi vseh 24 featurejev v pravilnem vrstnem redu
        row = {col: float(req.features.get(col, 0.0)) for col in store.naloga4_columns}

        # pripravi matriko za scaler: samo numerični stolpci (9)
        num_row = np.array(
            [row[col] for col in store.naloga4_numeric_cols],
            dtype=np.float32
        ).reshape(1, -1)

        # skaliraj samo numerične
        num_scaled = store.naloga4_scaler.transform(num_row).reshape(-1)

        #  vrni skalirane nazaj v row
        for i, col in enumerate(store.naloga4_numeric_cols):
            row[col] = float(num_scaled[i])

        #  končni vektor (1, 24) v pravilnem vrstnem redu
        X_final = np.array([row[col] for col in store.naloga4_columns], dtype=np.float32).reshape(1, -1)

        #  napovej
        if store.naloga4_model_type == "keras_h5":
            pred = store.naloga4_model.predict(X_final, verbose=0)
            y = float(pred[0][0])
        else:
            pred = store.naloga4_model.predict(X_final)
            y = float(pred[0])

        return {"prediction": y}

    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/predict/naloga6", response_model=PredictionResponse)
def predict_naloga6(req: Naloga6Request):
    try:
        vhod = make_time_series(req.values)  # (1,1,186)

        # skaliraj vhodne vrednosti (če scaler obstaja)
        if store.naloga6_scaler is not None:
            flat = np.array(req.values, dtype=np.float32).reshape(-1, 1)  # (186,1)
            flat_scaled = store.naloga6_scaler.transform(flat).reshape(1, 1, 186)
            vhod = flat_scaled

        pred = store.naloga6_model.predict(vhod, verbose=0)
        y_scaled = float(pred[0][0])

        # inverse transform napovedi 
        if store.naloga6_scaler is not None:
            y = float(store.naloga6_scaler.inverse_transform([[y_scaled]])[0][0])
        else:
            y = y_scaled

        return {"prediction": y}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/predict/naloga5", response_model=PredictionResponse)
def predict_naloga5(req: Naloga5Request):
    try:
        slika = decode_slika(req.image_base64)  # (1,100,100,1) v [0,1]
        print("IMG stats:", float(slika.min()), float(slika.max()), float(slika.mean()))
        # model je naučen na temnih oblikah na svetlem ozadju:
        # sliko s temnim ozadjem najprej obrni
        if float(slika.mean()) < 0.5:
            slika = 1.0 - slika
            used = "inverted"
        else:
            used = "normal"

        pred = store.naloga5_model.predict(slika, verbose=0)

        idx = int(pred.argmax())

        shape_index = {0: "circles", 1: "squares", 2: "triangles"}
        mapiranje = {"circles": "Rock", "squares": "Paper", "triangles": "Scissors"}

        shape = shape_index[idx]
        label = mapiranje[shape]

        print("NALOGA5 used:", used, "probs:", pred.tolist(), "idx:", idx, "shape:", shape, "label:", label)

        return {"prediction": label}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
