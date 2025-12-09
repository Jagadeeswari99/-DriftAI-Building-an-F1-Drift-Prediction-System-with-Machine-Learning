"""
Data loading and preprocessing utilities for DriftAI.
Includes synthetic data generation to keep the project runnable end-to-end.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src import config


def generate_synthetic_data(n_samples: int = 1200, noise: float = 0.6) -> pd.DataFrame:
    """Generate a realistic F1-style drift telemetry dataset."""
    rng = np.random.default_rng(config.GLOBAL_SEED)

    speed = rng.normal(160, 35, n_samples).clip(60, 320)
    steering = rng.normal(0, 8, n_samples)
    throttle = rng.uniform(15, 100, n_samples)
    brake = rng.uniform(0, 80, n_samples)
    gear = rng.integers(2, 8, n_samples)
    rpm = (speed * 55 + rng.normal(0, 800, n_samples)).clip(3000, 16000)
    track_temp = rng.normal(38, 6, n_samples).clip(20, 55)
    ambient_temp = rng.normal(24, 4, n_samples).clip(10, 40)
    humidity = rng.uniform(25, 85, n_samples)
    tire_pressure = rng.normal(24, 3, n_samples).clip(18, 32)
    suspension = rng.normal(45, 8, n_samples).clip(20, 70)
    lateral_g = rng.normal(1.8, 0.35, n_samples).clip(0.6, 3.2)
    longitudinal_g = rng.normal(0.4, 0.2, n_samples).clip(-1.2, 1.6)
    yaw_rate = rng.normal(0, 25, n_samples)
    boost = rng.normal(16, 4, n_samples).clip(8, 28)

    # Synthetic drift angle with physics-inspired relationships
    drift_angle = (
        0.12 * steering
        + 0.018 * throttle
        - 0.02 * brake
        + 0.003 * yaw_rate
        + 0.35 * lateral_g
        - 0.08 * longitudinal_g
        + 0.0004 * (speed - 140)
        + 0.01 * (boost - 14)
        + rng.normal(0, noise, n_samples)
    )

    data = pd.DataFrame(
        {
            "speed_km_h": speed,
            "steering_angle_deg": steering,
            "throttle_position_percent": throttle,
            "brake_pressure_bar": brake,
            "gear": gear,
            "engine_rpm": rpm,
            "track_temperature_c": track_temp,
            "ambient_temperature_c": ambient_temp,
            "humidity_percent": humidity,
            "total_tire_pressure_psi": tire_pressure,
            "average_suspension_travel_mm": suspension,
            "lateral_g_force": lateral_g,
            "longitudinal_g_force": longitudinal_g,
            "yaw_rate_deg_s": yaw_rate,
            "boost_pressure_psi": boost,
            config.TARGET_COL: drift_angle,
        }
    )
    return data


def load_data(path: Path | str = config.DATA_DIR / "drift_telemetry.csv") -> pd.DataFrame:
    """
    Load data from CSV. If missing, generate synthetic data and persist it.
    """
    path = Path(path)
    if not path.exists():
        data = generate_synthetic_data()
        path.parent.mkdir(parents=True, exist_ok=True)
        data.to_csv(path, index=False)
    else:
        data = pd.read_csv(path)

    # Basic validation
    expected_cols = set(config.FEATURES + [config.TARGET_COL])
    missing_cols = expected_cols.difference(data.columns)
    if missing_cols:
        raise ValueError(f"Dataset missing expected columns: {missing_cols}")

    return data


def preprocess_data(
    df: pd.DataFrame,
    test_size: float = 0.2,
    val_size: float = 0.2,
    random_state: int = config.GLOBAL_SEED,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, StandardScaler]:
    """
    Split and scale the data with validation for non-finite values.
    """
    df = df.replace([np.inf, -np.inf], np.nan).dropna()

    X = df[config.FEATURES].values
    y = df[config.TARGET_COL].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=val_size, random_state=random_state
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_val_scaled, X_test_scaled, y_train, y_val, y_test, scaler


def save_scaler_metadata(scaler: StandardScaler, path: Path | str) -> None:
    """Persist scaler parameters for transparency."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "n_features_in": int(scaler.n_features_in_),
    }
    path.write_text(json.dumps(meta, indent=2))


