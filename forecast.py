from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

HERE = Path(__file__).resolve().parent

# 1. Load fitted model globally so it is only loaded once at import time
MODEL_PATH = HERE / "model.pkl"
if not MODEL_PATH.exists():
    raise FileNotFoundError(f"model.pkl not found at {MODEL_PATH}")
MODEL = joblib.load(MODEL_PATH)

# 2. Load stations and precompute the 30-nearest neighbors distance matrix globally
STATIONS = pd.read_csv(HERE / "bihar_stations.csv", dtype={"sensor_id": str}).set_index("sensor_id")
xy = np.c_[(STATIONS.longitude - 85.5) * 100.3, (STATIONS.latitude - 25.7) * 110.6]
D = cdist(xy, xy)
np.fill_diagonal(D, np.inf)
NN30 = np.argsort(D, axis=1)[:, :30]

def forecast(history: pd.DataFrame, issue_time: pd.Timestamp) -> pd.Series:
    """history: wide hourly table (DatetimeIndex 'timestamp', one string column per sensor_id),
    every hour from 1 Jan 2024 00:00 up to and including issue_time.
    issue_time: 12:00 on some day (IST).
    Returns predicted PM2.5 for issue_time + 24 h, indexed by sensor_id (all 468 stations)."""

    # Extract the last 24 hours up to the issue_time
    window = history.loc[issue_time - pd.Timedelta(hours=23): issue_time]

    # Convert to a numpy array for vectorized operations (shape: 24, 468)
    A_win = window.to_numpy(dtype=float)

    # Extract baseline components
    A_now = A_win[-1, :]             # Current hour readings
    A_mean24 = A_win.mean(axis=0)    # 24h rolling mean for each station

    # Build the 30 features identically to the training logic
    own_24h = A_win[::-1].T          # Lags from current (t) down to t-23 (shape: 468, 24)
    nb_now10 = A_now[NN30[:, :10]].mean(axis=1)
    nb_24_10 = A_mean24[NN30[:, :10]].mean(axis=1)
    nb_now5  = A_now[NN30[:, :5]].mean(axis=1)
    nb_now20 = A_now[NN30[:, :20]].mean(axis=1)
    net_now  = np.full(468, A_now.mean())
    net_24   = np.full(468, A_mean24.mean())

    # Concatenate into the final (468, 30) feature matrix
    X_single = np.column_stack([
        own_24h,
        nb_now10,
        nb_24_10,
        nb_now5,
        nb_now20,
        net_now,
        net_24
    ])

    # Generate predictions
    prediction = MODEL.predict(X_single)

    # Clip negative predictions to 0 and return as a Pandas Series
    return pd.Series(np.clip(prediction, 0, None), index=history.columns, name="pm25_forecast")