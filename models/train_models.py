import sys
import os
import pandas as pd
import numpy as np
import requests
from datetime import datetime, timedelta

# Add project root to sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.ml_models import EnsembleRainfallPredictor

# Indian cities with coordinates
CITY_COORDS = {
    'Mumbai': (19.0760, 72.8777),
    'Delhi': (28.6139, 77.2090),
    'Bangalore': (12.9716, 77.5946),
    'Chennai': (13.0827, 80.2707),
    'Kolkata': (22.5726, 88.3639),
    'Hyderabad': (17.3850, 78.4867),
    'Pune': (18.5204, 73.8567),
    'Ahmedabad': (23.0225, 72.5714),
    'Jaipur': (26.9124, 75.7873),
    'Lucknow': (26.8467, 80.9462),
}


def fetch_historical_weather(city_name, lat, lon, start_date, end_date):
    """Fetch historical weather data from Open-Meteo API"""
    url = "https://archive-api.open-meteo.com/v1/archive"

    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start_date,
        "end_date": end_date,
        "daily": "temperature_2m_mean,relative_humidity_2m_mean,surface_pressure_mean,wind_speed_10m_max,precipitation_sum",
        "timezone": "Asia/Kolkata",
    }

    try:
        response = requests.get(url, params=params, timeout=30)
        response.raise_for_status()
        data = response.json()

        daily = data.get("daily", {})
        if "time" not in daily:
            print(f"No data returned for {city_name}")
            return pd.DataFrame()

        df = pd.DataFrame({
            "date": daily.get("time", []),
            "temperature": daily.get("temperature_2m_mean", []),
            "humidity": daily.get("relative_humidity_2m_mean", []),
            "pressure": daily.get("surface_pressure_mean", []),
            "wind_speed": daily.get("wind_speed_10m_max", []),
            "precipitation": daily.get("precipitation_sum", []),
        })

        df["city"] = city_name
        df["is_rainy"] = (df["precipitation"] > 1.0).astype(int)

        df.dropna(inplace=True)

        return df

    except Exception as e:
        print(f"Error fetching data for {city_name}: {e}")
        return pd.DataFrame()


def fetch_all_city_data():
    """Fetch 3 years historical data for all cities"""

    end_date = (datetime.now() - timedelta(days=5)).strftime("%Y-%m-%d")
    start_date = (datetime.now() - timedelta(days=365 * 3)).strftime("%Y-%m-%d")

    all_data = []

    for city, (lat, lon) in CITY_COORDS.items():
        print(f"Fetching data for {city}...")
        df = fetch_historical_weather(city, lat, lon, start_date, end_date)

        if not df.empty:
            all_data.append(df)
            print(f"Collected {len(df)} rows")

    if all_data:
        combined = pd.concat(all_data, ignore_index=True)

        save_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "weather_dataset.csv"
        )

        combined.to_csv(save_path, index=False)

        print(f"\nDataset saved: {save_path}")
        print(f"Total records: {len(combined)}")

        return combined

    return pd.DataFrame()


def generate_fallback_data(n_samples=10000):
    """Generate simulated weather data if API fails"""

    np.random.seed(42)

    temperature = np.random.normal(28, 6, n_samples)
    humidity = np.random.normal(65, 18, n_samples)
    pressure = np.random.normal(1010, 8, n_samples)
    wind_speed = np.abs(np.random.normal(12, 6, n_samples))

    rain_score = (
        0.4 * ((humidity - 40) / 60).clip(0, 1)
        + 0.25 * ((1020 - pressure) / 20).clip(0, 1)
        + 0.15 * ((temperature - 20) / 15).clip(0, 1)
        + 0.2 * ((wind_speed - 5) / 20).clip(0, 1)
        + np.random.normal(0, 0.1, n_samples)
    ).clip(0, 1)

    rainfall = np.random.binomial(1, rain_score)

    data = pd.DataFrame({
        "temperature": temperature,
        "humidity": humidity,
        "pressure": pressure,
        "wind_speed": wind_speed,
        "is_rainy": rainfall,
    })

    return data


def train_and_save_models():
    """Train ML models and save them"""

    dataset_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "weather_dataset.csv"
    )

    if os.path.exists(dataset_path):
        print("Loading existing dataset...")
        data = pd.read_csv(dataset_path)
    else:
        print("Downloading data from Open-Meteo API...")
        data = fetch_all_city_data()

    if data.empty or len(data) < 100:
        print("Using fallback simulated data...")
        data = generate_fallback_data(10000)

    feature_cols = ["temperature", "humidity", "pressure", "wind_speed"]
    target_col = "is_rainy"

    X = data[feature_cols].fillna(data[feature_cols].mean())
    y = data[target_col].fillna(0).astype(int)

    print(f"\nTraining samples: {len(X)}")
    print(f"Rain cases: {y.sum()}")
    print(f"No rain cases: {len(y) - y.sum()}")

    predictor = EnsembleRainfallPredictor()

    metrics = predictor.train_models(X, y)

    print("\nModel Performance:")
    for model, model_metrics in metrics.items():
        print(f"\n{model}")
        for metric, value in model_metrics.items():
            print(f"{metric}: {value:.4f}")

    predictor.save_models()

    print("\nModels saved successfully!")

    return predictor, metrics


if __name__ == "__main__":
    train_and_save_models()