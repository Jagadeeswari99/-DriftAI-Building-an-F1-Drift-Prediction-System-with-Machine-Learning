"""
End-to-end pipeline to train, evaluate, and visualize DriftAI models.
Run:
    python -m src.pipeline
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src import config
from src.data_utils import load_data, preprocess_data, save_scaler_metadata
from src.evaluation import evaluate_predictions, summarize_models
from src.modeling import (
    TF_AVAILABLE,
    build_dnn,
    hyperparameter_search_rf,
    save_model,
    train_dnn,
)
from src.visualization import (
    actual_vs_pred_plot,
    dashboard_mockup,
    drift_angle_vector_plot,
    feature_importance_plot,
    interactive_surface_plotly,
    model_comparison_chart,
    residual_error_plot,
    training_curve_plot,
)


def main():
    data = load_data()
    X_full = data[config.FEATURES].values
    y_full = data[config.TARGET_COL].values
    X_train, X_val, X_test, y_train, y_val, y_test, scaler = preprocess_data(data)
    save_scaler_metadata(scaler, config.MODELS_DIR / "scaler.json")

    # Train models
    dnn = None
    history = {}
    if TF_AVAILABLE:
        try:
            dnn = build_dnn(X_train.shape[1])
            dnn, history = train_dnn(dnn, X_train, y_train, X_val, y_val)
        except RuntimeError as exc:
            print(f"[WARN] Skipping DNN training: {exc}")
            dnn = None
            history = {}
    else:
        print(
            "[WARN] TensorFlow not available. DNN skipped. "
            "Install tensorflow==2.17.0 on Python 3.11 for full pipeline."
        )
    rf = hyperparameter_search_rf(X_train, y_train)

    # Evaluate
    rf_pred = rf.predict(X_test)

    metrics = {}
    if dnn is not None:
        dnn_pred = dnn.predict(X_test).flatten()
        dnn_result = evaluate_predictions(y_test, dnn_pred)
        metrics["DNN"] = {"MSE": dnn_result.mse, "R2": dnn_result.r2}
    else:
        dnn_pred = None

    rf_result = evaluate_predictions(y_test, rf_pred)
    metrics["RandomForest"] = {"MSE": rf_result.mse, "R2": rf_result.r2}

    # Persist metrics
    (config.MODELS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    if dnn is not None:
        save_model(dnn, config.MODELS_DIR / "dnn_model.keras")
    save_model(rf, config.MODELS_DIR / "rf_model.joblib")

    # Visualizations
    figs = config.FIGURES_DIR
    if dnn_pred is not None:
        actual_vs_pred_plot(y_test, dnn_pred, figs / "actual_vs_pred_dnn.png")
        residual_error_plot(dnn_pred - y_test, figs / "residuals_dnn.png")
        training_curve_plot(history, figs / "training_curve.png")
    actual_vs_pred_plot(y_test, rf_pred, figs / "actual_vs_pred_rf.png", title="Actual vs Predicted (RF)")
    residual_error_plot(rf_pred - y_test, figs / "residuals_rf.png", title="Residuals (Random Forest)")
    feature_importance_plot(
        config.FEATURES,
        rf.feature_importances_,
        figs / "feature_importance_rf.png",
    )
    model_comparison_chart(metrics, figs / "model_comparison.png")
    drift_angle_vector_plot(float(np.median(y_test)), figs / "drift_angle_vector.png")
    dashboard_mockup(figs / "dashboard_mockup.png")
    interactive_surface_plotly(
        X_full[:400],
        y_full[:400],
        figs / "feature_surface.html",
        feature_x=0,
        feature_y=1,
    )

    print("Pipeline complete. Metrics:", metrics)


if __name__ == "__main__":
    main()


