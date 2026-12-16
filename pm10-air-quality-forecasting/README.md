# PM10 Air Quality Forecasting

Forecasting next-hour **PM10 particulate matter concentration** with a recurrent neural network (GRU), served as a **REST API (FastAPI)** and packaged with **Docker**.

Individual project for the *Machine Learning* course, MSc Informatics and Data Technologies, FERI, University of Maribor (2025/26).

## Results

Two recurrent architectures were trained on the same features and compared on a held-out test set:

| Model | MAE (µg/m³) | MAPE (%) | MSE | Explained variance |
|---|---|---|---|---|
| **GRU** (selected) | **2.48** | **20.4** | **14.56** | 0.905 |
| LSTM | 2.53 | 20.8 | 14.57 | 0.905 |

GRU was selected as the final model: slightly lower error with fewer parameters.

## Approach

1. **Exploratory data analysis** of ~14,100 hourly measurements (PM10, PM2.5 and weather variables): distributions, skewness and kurtosis, missing values, correlations.
2. **Preprocessing**: imputation of missing values, `log1p` transformation of highly skewed variables, standardisation.
3. **Feature engineering** (8 features):
   - lag features: `pm10_lag_1`, `pm10_lag_24`
   - rolling means: `pm10_roll_3`, `pm10_roll_24`
   - cyclical time encoding: `hour_sin`, `hour_cos`, `dow_sin`, `dow_cos`
4. **Modelling**: sliding window of the last **24 hours** → prediction for the next hour. Architecture: GRU(32) → GRU(32) → Dense(16) → Dense(1).
5. **Deployment**: the trained model, scalers and metadata are saved in `artifacts/` and loaded by a FastAPI service. The API recomputes all features from raw input, so the client only sends timestamps and PM10 values.

The full analysis, training and evaluation are in [`projketna.ipynb`](projketna.ipynb).

## API

### `POST /predict`

Send at least **48 consecutive hourly** measurements (24 for the input window + 24 needed to compute `pm10_lag_24`):

```json
{
  "records": [
    {"datetime": "2025-01-01 00:00:00", "pm10": 83.0},
    {"datetime": "2025-01-01 01:00:00", "pm10": 89.0},
    "... 48 records in total ..."
  ]
}
```

Response — predicted PM10 for the next hour in µg/m³:

```json
{"prediction": 16.51}
```

Interactive documentation (Swagger UI) is available at `http://127.0.0.1:8000/docs`.

![Example prediction in Swagger UI](podatki1.png)

## Running locally

### With Docker

```bash
docker build -t pm10-api .
docker run -p 8000:8000 pm10-api
```

### Without Docker (Python 3.11+)

```bash
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Linux / macOS
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Then open `http://127.0.0.1:8000/docs`.

## Project structure

```
pm10-air-quality-forecasting/
├── app/
│   ├── main.py                  # FastAPI app, model loading, /predict endpoint
│   ├── feature_engineering.py   # builds lag, rolling and cyclical features from raw records
│   └── schemas.py               # request / response models (Pydantic)
├── artifacts/
│   ├── pm10_model.keras         # trained GRU model
│   ├── x_scaler.pkl             # input feature scaler
│   ├── y_scaler.pkl             # target scaler
│   └── metadata.json            # window size, feature list, target column
├── projketna.ipynb              # EDA, feature engineering, training, evaluation
├── Dockerfile
└── requirements.txt
```

## Data

The dataset (hourly PM10, PM2.5 and weather measurements) was provided as part of the course and is not included in this repository. The trained model in `artifacts/` lets you run the API without it.

## Tech stack

Python · TensorFlow / Keras · scikit-learn · pandas · NumPy · FastAPI · Uvicorn · Docker
