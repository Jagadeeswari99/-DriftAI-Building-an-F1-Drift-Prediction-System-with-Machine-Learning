"""Project-wide configuration for DriftAI."""

from pathlib import Path
import numpy as np
import random
import os

# Base paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
FIGURES_DIR = BASE_DIR / "reports" / "figures"

# Ensure key directories exist
for _p in (DATA_DIR, MODELS_DIR, FIGURES_DIR):
    _p.mkdir(parents=True, exist_ok=True)

# Reproducibility
GLOBAL_SEED = 42
np.random.seed(GLOBAL_SEED)
random.seed(GLOBAL_SEED)
os.environ["PYTHONHASHSEED"] = str(GLOBAL_SEED)

# Plot styling
LIGHT_PALETTE = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]
DARK_PALETTE = ["#6ba8ff", "#ffb347", "#7dd87d", "#ff6f69", "#c9a0ff"]
FONT_FAMILY = "DejaVu Sans"
FIG_DPI = 320
FIG_FIGSIZE = (8, 6)

# Dataset fields
TARGET_COL = "drift_angle_deg"
FEATURES = [
    "speed_km_h",
    "steering_angle_deg",
    "throttle_position_percent",
    "brake_pressure_bar",
    "gear",
    "engine_rpm",
    "track_temperature_c",
    "ambient_temperature_c",
    "humidity_percent",
    "total_tire_pressure_psi",
    "average_suspension_travel_mm",
    "lateral_g_force",
    "longitudinal_g_force",
    "yaw_rate_deg_s",
    "boost_pressure_psi",
]


