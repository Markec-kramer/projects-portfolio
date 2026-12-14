# app/feature_engineering.py
import numpy as np
import pandas as pd
from typing import List, Dict, Tuple

def create_features_from_records(
    records: List[Dict],
    time_col: str,
    window_size: int,
    feature_columns: List[str],
) -> Tuple[pd.DataFrame, np.ndarray]:
    

    podatki = pd.DataFrame(records)

    if time_col not in podatki.columns:
        raise ValueError(f"Manjka časovni stolpec '{time_col}' v recordih.")

    # datetime  sort
    podatki[time_col] = pd.to_datetime(podatki[time_col])
    podatki = podatki.sort_values(time_col).reset_index(drop=True)

    # pm10 se isce
    if "pm10" not in podatki.columns:
        raise ValueError("Manjka stolpec 'pm10' v recordih.")

    # numeric
    podatki["pm10"] = pd.to_numeric(podatki["pm10"], errors="coerce")

    # time features
    podatki["hour"] = podatki[time_col].dt.hour
    podatki["dayofweek"] = podatki[time_col].dt.dayofweek

    podatki["hour_sin"] = np.sin(2 * np.pi * podatki["hour"] / 24)
    podatki["hour_cos"] = np.cos(2 * np.pi * podatki["hour"] / 24)
    podatki["dow_sin"] = np.sin(2 * np.pi * podatki["dayofweek"] / 7)
    podatki["dow_cos"] = np.cos(2 * np.pi * podatki["dayofweek"] / 7)

    # lags  rolling
    podatki["pm10_lag_1"] = podatki["pm10"].shift(1)
    podatki["pm10_lag_24"] = podatki["pm10"].shift(24)
    podatki["pm10_roll_3"] = podatki["pm10"].rolling(window=3).mean()
    podatki["pm10_roll_24"] = podatki["pm10"].rolling(window=24).mean()

    # odstanimo vse vrstice brez vseh feature 
    podatki = podatki.dropna(subset=feature_columns).reset_index(drop=True)

    if len(podatki) < window_size:
        raise ValueError(
            f"Premalo veljavnih zapisov po feature engineeringu: {len(podatki)}. "
            f"Pošlji vsaj {window_size + 24} zapisov (zaradi pm10_lag_24)."
        )
    X = podatki[feature_columns].values.astype(np.float32)
    X_last = X[-window_size:].reshape(1, window_size, len(feature_columns))


    return podatki, X_last
