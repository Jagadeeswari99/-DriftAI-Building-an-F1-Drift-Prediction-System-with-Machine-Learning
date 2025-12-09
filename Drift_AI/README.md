<div align="center">

# DriftAI — Drift Angle Intelligence for Motorsport

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.x-ff4b4b)](https://streamlit.io/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Predict, visualize, and demo drift angles with research-grade charts and a premium dashboard.**

</div>

---

## Overview
DriftAI models the relationship between vehicle telemetry and drift angle to give engineers instant feedback on stability, setup, and driver inputs. The project ships with a fully reproducible pipeline, high-end visualizations (HD, light/dark themes), and a neon-dark Streamlit dashboard.

### Why it matters
- Drift angle is a key indicator of grip balance and stability.
- Better drift control improves lap consistency, tire life, and safety margins.
- Real-time insight shortens setup loops for both drivers and race engineers.

---

## Dataset
- **Type:** Synthetic F1-style telemetry (speed, steering, throttle, brake, g-forces, temperatures, pressures).
- **Target:** `drift_angle_deg`
- **Shape:** 1,200 rows × 15 features (auto-generated if no CSV is found).
- **Generation:** Physics-inspired relationships with noise for realism (`src/data_utils.py`).

---

## Pipeline
```text
Raw / Synthetic Telemetry
        │
        ├── load_data()  → validation
        ├── preprocess_data() → train/val/test + scaling
        ├── train_dnn()  → tuned dropout + early stopping
        ├── hyperparameter_search_rf() → grid over depth/trees
        ├── evaluate_predictions() → R², MSE, residuals
        └── visualization.py → HD plots (light/dark)
```

---

## Models & Results (current run on Python 3.12, RF only)
| Model | R² | MSE |
| --- | --- | --- |
| Random Forest | 0.757 | 0.462 |

> DNN is skipped on Python 3.12 due to TensorFlow DLL limits. To run DNN + get higher scores, use Python 3.11 with `tensorflow==2.17.0` (CPU) and rerun the pipeline.

**Interpretation**
- RF currently drives the metrics; DNN requires a TF-compatible environment.
- Residuals center near zero with moderate spread → manageable bias/variance for RF.
- Feature importance: steering angle, throttle, lateral g, yaw rate, and speed dominate — consistent with drift physics.

**Evaluation visuals** (exported to `reports/figures/`):
- Actual vs Predicted scatter with identity line + correlation text.
- Residual histogram + KDE with mean/std/variance annotations.
- Error distribution highlighting over/under-prediction around zero line.
- Side-by-side model comparison (R² & MSE).

---

## Visualizations (HD, 320+ DPI)
All generated via `src/visualization.py` (light/dark themes):
- Actual vs Predicted drift angle (scatter + marginals + identity line + correlation).
- Residual error histogram + KDE with mean/std/variance annotations.
- Random Forest feature importance (horizontal bars + labels).
- Drift angle vector plot on circular grid.
- Model comparison chart (R² & MSE).
- Training curve with early-stopping marker.
- 3D steering–speed–drift surface (Plotly).
- Dashboard mockup (Matplotlib shapes).

Example snippet to embed in README once generated:
```md
![Actual vs Predicted](reports/figures/actual_vs_pred_rf.png)
![Residuals](reports/figures/residuals_rf.png)
![Feature Importance](reports/figures/feature_importance_rf.png)
```

---

## Feature Importance (RF) — Why It Matters
- **Steering angle:** Primary driver of lateral slip; directly shifts drift angle.
- **Throttle position:** Modulates rear-axle torque and breakaway onset.
- **Lateral g-force:** Captures combined effect of speed + corner radius.
- **Yaw rate:** Encodes rotational dynamics and oversteer/understeer balance.
- **Speed:** Scales aerodynamic load and tire slip behavior.

These align with vehicle dynamics: steering and throttle set intent, while lateral g and yaw capture the resulting motion.

---

## Folder Structure
```
.
├── data/                 # telemetry CSV (auto-created if missing)
├── dashboard/            # Streamlit app (dark neon)
├── models/               # saved models + scaler + metrics
├── notebooks/            # exploratory notebooks
├── reports/figures/      # exported HD plots
├── src/                  # pipeline modules
│   ├── config.py
│   ├── data_utils.py
│   ├── evaluation.py
│   ├── modeling.py
│   ├── pipeline.py
│   └── visualization.py
└── README.md
```

---

## Quickstart
```bash
python -m venv .venv
source .venv/bin/activate  # or .venv\Scripts\activate on Windows
pip install -r requirements.txt  # create based on imports in src/

# Run full pipeline (train + metrics + HD plots)
python -m src.pipeline

# Launch dashboard
streamlit run dashboard/app.py
```

### Environment notes
- Recommended for full pipeline (RF + DNN): **Python 3.11** with `tensorflow==2.17.0` (CPU).
- On **Python 3.12**, TensorFlow may not load; the pipeline and dashboard will fall back to RF-only.

---

## Streamlit Dashboard (premium UI)
- Dark mode with neon accents.
- Live drift vector animation.
- Model comparison panel with R² / MSE.
- Top-5 feature importance (RF).
- Range sliders with tooltips.
- Download predictions as CSV.
- “Use Sample Telemetry” quick-fill.
- Optional telemetry simulation snippet.

---

## How to Reproduce
1. Clone the repo.
2. Install dependencies.
3. Run `python -m src.pipeline` to train and export PNGs to `reports/figures/`.
4. Open `reports/figures/` and embed in your docs or dashboard.

---

## Future Work
- Add XGBoost + SHAP for deeper interpretability.
- Calibrated uncertainty estimates for drift predictions.
- Live CAN/UDP ingest for trackside use.
- Edge deployment (NVIDIA Jetson) for in-car feedback.

---

## Credits
- Built by Jagadeeswari JM.
- Visualization & refactor assistance by ChatGPT (DriftAI polish pass).

