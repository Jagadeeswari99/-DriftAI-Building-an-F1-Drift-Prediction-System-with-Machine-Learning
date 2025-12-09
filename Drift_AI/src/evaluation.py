"""Evaluation utilities for DriftAI models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
from sklearn.metrics import mean_squared_error, r2_score


@dataclass
class EvalResult:
    mse: float
    r2: float
    y_true: np.ndarray
    y_pred: np.ndarray


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> EvalResult:
    """Compute regression metrics."""
    mse = float(mean_squared_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    return EvalResult(mse=mse, r2=r2, y_true=y_true, y_pred=y_pred)


def summarize_models(dnn: EvalResult, rf: EvalResult) -> Dict[str, Dict[str, float]]:
    """Return a dictionary summarizing both models."""
    return {
        "DNN": {"MSE": dnn.mse, "R2": dnn.r2},
        "RandomForest": {"MSE": rf.mse, "R2": rf.r2},
    }


