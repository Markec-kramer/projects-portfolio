# Multi-Model ML API

One **FastAPI** service, packaged with **Docker**, that serves three machine learning models of different types: **regression on tabular data**, **image classification** and **time-series forecasting**. Each model has its own endpoint and its own preprocessing pipeline.

Built during the *Machine Learning* course, MSc Informatics and Data Technologies, FERI, University of Maribor (2025/26).

## Models

| Endpoint | Task | Model | Input | Result |
|---|---|---|---|---|
| `POST /predict/naloga4` | Predict the number of **rented bikes** in a given hour | ExtraTrees (best of several ensemble methods) | 24 weather and calendar features | RMSE ≈ 148 bikes |
| `POST /predict/naloga5` | Classify a hand-drawn **shape** (circle / square / triangle), mapped to rock / paper / scissors | CNN, 100×100 grayscale | image as base64 | 98.3 % test accuracy |
| `POST /predict/naloga6` | Forecast **free bike stands** at a MBajk (Maribor bike sharing) station | Recurrent neural network (RNN, GRU and LSTM compared) | last 186 values | RMSE 1.77 stands |

### 1. Bike rental regression (`naloga4`)
Weather (temperature, humidity, wind, visibility, dew point, solar radiation, rain, snow) and calendar features (hour, day, month, weekday, season, holiday, working day) with engineered features such as `temp_x_humidity`, `dew_temp_ratio` and `is_weekend`. The API scales the numeric features with the saved scaler and fills any missing one-hot columns with 0.

### 2. Shape classification (`naloga5`)
The image is decoded from base64, flattened onto a white background if it has transparency, converted to grayscale and resized to 100×100. Images with a dark background are inverted first, so both dark-on-light and light-on-dark drawings work. The CNN (4 convolutional layers, global average pooling, dropout) was trained with data augmentation (rotation, shift, zoom, flip) — see [`train_shapes_cnn.py`](train_shapes_cnn.py).

### 3. MBajk station forecasting (`naloga6`)
Univariate time-series model: a sliding window of the last 186 measurements of available bike stands predicts the next value. RNN, GRU and LSTM were compared on univariate and multivariate inputs; the univariate RNN had the lowest RMSE.

## Running the API

### With Docker (recommended)

```bash
docker build -t multi-model-ml-api .
docker run -p 8000:8000 multi-model-ml-api
```

### Without Docker (Python 3.11+)

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux / macOS
pip install -r requirements.txt
uvicorn app.main:app --reload
```

The API starts at `http://127.0.0.1:8000`. Loading the models takes about 10–20 seconds; it is ready when the log shows `Application startup complete`.

## Testing

### Option 1: test script

With the API running, open a second terminal in this folder and run:

```bash
python test_api.py
```

It sends the example requests from [`examples/`](examples/) to all three endpoints. Expected output:

```
1) Bike rentals (actual: 223)
   prediction: 327.08
2) Shape classification
   circle.png -> Rock (expected: Rock)
   square.png -> Paper (expected: Paper)
   triangle.png -> Scissors (expected: Scissors)
3) MBajk free bike stands (actual next value: 18)
   prediction: 13.98
```

The script uses only the Python standard library, so it runs without installing anything. To test a different address: `python test_api.py http://host:port`.

### Option 2: Swagger UI

Open `http://127.0.0.1:8000/docs`, choose an endpoint → **Try it out**, paste a request body and click **Execute**.

**`/predict/naloga4`** — paste the contents of [`examples/bike_rentals.json`](examples/bike_rentals.json):

```json
{
  "features": {
    "temperature": 21.8, "hour": 16, "humidity": 97, "wind_speed": 1.8,
    "visibility": 206, "dew_point_temperature": 21.2, "solar_radiation": 0.18,
    "rainfall": 0, "snowfall": 0, "month": 5, "year": 2018, "day": 16,
    "weekday": 2, "is_weekend": 0, "dew_temp_ratio": 0.9725, "temp_x_humidity": 2114.6,
    "seasons_Spring": 1, "holiday_No Holiday": 1, "work_hours_Yes": 1
  }
}
```

**`/predict/naloga5`** — the image as a base64 string (a `data:image/png;base64,...` prefix is also accepted):

```json
{"image_base64": "iVBORw0KGgoAAAANSUhEUgAA..."}
```

**`/predict/naloga6`** — paste the contents of [`examples/mbajk_stands.json`](examples/mbajk_stands.json) (exactly 186 numbers):

```json
{"values": [14, 1, 22, 21, 18, "... 186 values in total ..."]}
```

Every endpoint returns:

```json
{"prediction": 327.08}
```

## Project structure

```
multi-model-ml-api/
├── app/
│   ├── main.py              # FastAPI app and the three /predict endpoints
│   ├── model_loader.py      # loads all models, scalers and metadata at startup
│   ├── schemas.py           # request / response models (Pydantic)
│   └── utils.py             # image decoding and time-series input checks
├── models/                  # trained models, scalers, feature lists, metadata
├── examples/                # example requests used by test_api.py
├── train_shapes_cnn.py      # training script for the shape classification CNN
├── test_api.py              # sends the example requests to a running API
├── Dockerfile
└── requirements.txt
```

## Tech stack

Python · TensorFlow / Keras · scikit-learn · pandas · NumPy · Pillow · FastAPI · Uvicorn · Docker
