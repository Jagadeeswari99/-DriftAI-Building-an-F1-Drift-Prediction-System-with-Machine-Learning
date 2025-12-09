"""Model creation and training helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV
import joblib
from typing import Any

from src import config

# Optional TensorFlow import with graceful fallback
try:  # pragma: no cover - runtime dependency
    import tensorflow as tf
    from tensorflow.keras import Sequential
    from tensorflow.keras.callbacks import EarlyStopping
    from tensorflow.keras.layers import Dense, Dropout
    from tensorflow.keras.optimizers import Adam

    TF_AVAILABLE = True
    TF_IMPORT_ERROR: Exception | None = None
except Exception as exc:  # pragma: no cover
    TF_AVAILABLE = False
    TF_IMPORT_ERROR = exc
    Sequential = Any  # type: ignore
    EarlyStopping = Dropout = Dense = Adam = Any  # type: ignore


def build_dnn(input_dim: int, dropout_rate: float = 0.25) -> Sequential:
    """Construct a compact DNN with tuned dropout."""
    if not TF_AVAILABLE:
        raise RuntimeError(
            "TensorFlow is not available. Install a compatible wheel (e.g., tensorflow==2.17.0 on Python 3.11) "
            "or run the pipeline with the RF model only. "
            f"Original import error: {TF_IMPORT_ERROR}"
        )
    tf.random.set_seed(config.GLOBAL_SEED)
    model = Sequential(
        [
            Dense(128, activation="relu", input_shape=(input_dim,)),
            Dropout(dropout_rate),
            Dense(64, activation="relu"),
            Dropout(dropout_rate),
            Dense(32, activation="relu"),
            Dropout(dropout_rate / 1.5),
            Dense(1),
        ]
    )
    model.compile(optimizer=Adam(learning_rate=1e-3), loss="mse")
    return model


def train_dnn(
    model: Sequential,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int = 150,
    batch_size: int = 32,
) -> Tuple[Sequential, dict]:
    """Train the DNN with early stopping and return history."""
    if not TF_AVAILABLE:
        raise RuntimeError("TensorFlow is required to train the DNN.")
    early_stop = EarlyStopping(
        monitor="val_loss", patience=12, restore_best_weights=True
    )
    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[early_stop],
        verbose=0,
    )
    return model, history.history


def hyperparameter_search_rf(
    X_train: np.ndarray, y_train: np.ndarray, random_state: int = config.GLOBAL_SEED
) -> RandomForestRegressor:
    """Grid-search a RandomForestRegressor with sensible bounds."""
    rf = RandomForestRegressor(random_state=random_state, n_jobs=-1)
    grid = {
        "n_estimators": [120, 180, 240],
        "max_depth": [None, 12, 18],
        "min_samples_leaf": [1, 2, 4],
        "max_features": ["sqrt", None],
    }
    search = GridSearchCV(
        rf,
        grid,
        scoring="r2",
        cv=3,
        n_jobs=-1,
        verbose=0,
    )
    search.fit(X_train, y_train)
    return search.best_estimator_


def save_model(model, path: Path | str) -> None:
    """Persist a model to disk, handling Keras vs scikit-learn."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if hasattr(model, "save"):
        model.save(path)
    else:
        joblib.dump(model, path)


def load_model(path: Path | str):
    """Load a persisted model."""
    path = Path(path)
    if path.suffix in {".h5", ".keras"}:
        from tensorflow.keras.models import load_model

        return load_model(path)
    return joblib.load(path)


