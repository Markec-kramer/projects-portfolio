import os
import json
import pickle
import joblib
import tensorflow as tf

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")

class Store:
    naloga4_model = None
    naloga4_model_type = None
    naloga4_scaler = None
    naloga4_columns = None
    naloga4_numeric_cols = None

    naloga6_model = None
    naloga6_scaler = None

    naloga5_model = None

store = Store()

def _load_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def load_models():
    # ---------- NALOGA 4 ----------
    meta4_path = os.path.join(MODELS_DIR, "naloga4_meta.json")
    meta4 = _load_json(meta4_path)

    model4_path = os.path.join(MODELS_DIR, meta4["model_file"])
    store.naloga4_model_type = meta4.get("model_type", "keras_h5")

    if store.naloga4_model_type == "keras_h5":
        store.naloga4_model = tf.keras.models.load_model(model4_path, compile=False)
    elif store.naloga4_model_type == "sklearn_joblib":
        store.naloga4_model = joblib.load(model4_path)
    else:
        raise ValueError(f"Unknown naloga4 model_type: {store.naloga4_model_type}")

    with open(os.path.join(MODELS_DIR, meta4["scaler_file"]), "rb") as f:
        store.naloga4_scaler = pickle.load(f)

    store.naloga4_columns = _load_json(os.path.join(MODELS_DIR, meta4["columns_file"]))
    print("NALOGA4 columns loaded:", len(store.naloga4_columns), store.naloga4_columns)
    store.naloga4_numeric_cols = _load_json(os.path.join(MODELS_DIR, meta4["numeric_columns_file"]))
    print("NALOGA4 columns loaded:", len(store.naloga4_columns))
    print("NALOGA4 numeric cols loaded:", len(store.naloga4_numeric_cols))



    # ---------- NALOGA 6 ----------
    meta6 = _load_json(os.path.join(MODELS_DIR, "naloga6_meta.json"))
    model6_path = os.path.join(MODELS_DIR, meta6["model_file"])
    store.naloga6_model = tf.keras.models.load_model(model6_path, compile=False)

    with open(os.path.join(MODELS_DIR, meta6["scaler_file"]), "rb") as f:
        store.naloga6_scaler = pickle.load(f)

    # ---------- NALOGA 5 ----------
    store.naloga5_model = tf.keras.models.load_model(
        os.path.join(MODELS_DIR, "best_model_cnn.h5"),
        compile=False
    )

