"""
C3: Surrogate-model-based configuration pruning before full training.
Uses a GP + RF ensemble to predict accuracy and prune poor configs.
"""

import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern
from sklearn.ensemble import RandomForestRegressor
from config import SURROGATE_MIN_TRIALS, SURROGATE_PRUNE_THRESHOLD


OBJECTIVE_KEYS = ("neg_accuracy", "energy_kwh", "train_time_sec")


def _fit_single_target(X, y):
    """Fit a GP + RF pair for one surrogate target."""
    gp = GaussianProcessRegressor(
        kernel=Matern(nu=2.5), alpha=1e-6, normalize_y=True
    )
    try:
        gp.fit(X, y)
    except Exception:
        gp = None

    rf = RandomForestRegressor(n_estimators=50, random_state=42)
    rf.fit(X, y)
    return {"gp": gp, "rf": rf}


def _predict_single_target(config, model_pair):
    """Predict one surrogate target from a GP/RF pair."""
    config = np.array(config).reshape(1, -1)
    rf_pred = model_pair["rf"].predict(config)[0]

    if model_pair["gp"] is not None:
        try:
            gp_pred = model_pair["gp"].predict(config)[0]
            return float((gp_pred + rf_pred) / 2.0)
        except Exception:
            pass

    return float(rf_pred)


def train_surrogate(X, Y):
    """
    C3: Train GP + RF ensemble on completed trial results.

    Returns {"gp": gp_model, "rf": rf_model} or None if insufficient data.
    """
    X = np.array(X)
    Y = np.array(Y)

    if len(X) < SURROGATE_MIN_TRIALS:
        return None

    if Y.ndim == 1:
        Y = Y.reshape(-1, 1)

    models = {}
    for idx in range(Y.shape[1]):
        key = OBJECTIVE_KEYS[idx] if idx < len(OBJECTIVE_KEYS) else f"target_{idx}"
        models[key] = _fit_single_target(X, Y[:, idx])

    return models


def predict_objectives(config, models):
    """Predict all supported objectives for a configuration."""
    if models is None:
        return np.array([])

    preds = []
    for key in OBJECTIVE_KEYS:
        if key in models:
            preds.append(_predict_single_target(config, models[key]))
    return np.array(preds, dtype=float)


def predict_accuracy(config, models):
    """Compatibility wrapper returning predicted validation accuracy."""
    preds = predict_objectives(config, models)
    if preds.size == 0:
        return 0.0
    return float(-preds[0]) if "neg_accuracy" in models else float(preds[0])


def should_prune(config, models, pareto_objectives=None, threshold=SURROGATE_PRUNE_THRESHOLD):
    """
    C3: Returns True if the predicted objectives are dominated by the current
    Pareto front. Falls back to accuracy-threshold pruning only when no Pareto
    front is available yet.
    """
    if models is None:
        return False

    pred_obj = predict_objectives(config, models)
    if pred_obj.size == 0:
        return False

    if pareto_objectives is not None:
        pareto_objectives = np.atleast_2d(pareto_objectives)
        if pareto_objectives.size > 0:
            dominated = np.any(
                np.all(pareto_objectives <= pred_obj, axis=1)
                & np.any(pareto_objectives < pred_obj, axis=1)
            )
            if dominated:
                return True

    return (-pred_obj[0]) < threshold
