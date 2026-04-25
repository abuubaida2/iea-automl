"""
C2: Meta-learning knowledge base for warm-starting BO and NSGA-II.
Stores and retrieves prior trial results in JSON format.
"""

import json
import numpy as np
from optimization.search_space import encode_config


def load_knowledge_base(path):
    """C2: Load prior trial results from JSON knowledge base."""
    with open(path, "r") as f:
        return json.load(f)


def save_knowledge_base(kb, path):
    """C2: Persist knowledge base to JSON."""
    with open(path, "w") as f:
        json.dump(kb, f, indent=2)


def get_prior_configs(kb, domain, model_name):
    """
    C2: Extract prior configs and accuracies for warm-starting.

    Returns (X, Y) where:
        X: np.ndarray of shape (n, 4) — encoded config vectors
        Y: np.ndarray of shape (n,) — validation accuracies
    """
    matching = [
        e for e in kb if e["domain"] == domain and e["model"] == model_name
    ]
    if not matching:
        return np.array([]).reshape(0, 4), np.array([])

    X = np.array([encode_config(e["hyperparams"], model_name) for e in matching])
    Y = np.array([e["val_accuracy"] for e in matching])
    return X, Y


def get_prior_objectives(kb, domain, model_name):
    """
    C2: Extract full objectives (for NSGA-II population seeding).

    Returns (X, objectives) where objectives columns are:
        [-val_accuracy, energy_kwh, train_time_sec]  (all minimized)
    """
    matching = [
        e for e in kb if e["domain"] == domain and e["model"] == model_name
    ]
    if not matching:
        return np.array([]).reshape(0, 4), np.array([]).reshape(0, 3)

    X = np.array([encode_config(e["hyperparams"], model_name) for e in matching])
    objectives = np.array([
        [-e["val_accuracy"], e["energy_kwh"], e["train_time_sec"]]
        for e in matching
    ])
    return X, objectives


def append_trial(kb, domain, model_name, config_dict, result, path):
    """C2: Append a completed trial to knowledge base and save immediately."""
    entry = {
        "domain": domain,
        "model": model_name,
        "hyperparams": config_dict,
        "val_accuracy": result["val_accuracy"],
        "energy_kwh": result["energy_kwh"],
        "train_time_sec": result["train_time_sec"],
    }
    kb.append(entry)
    save_knowledge_base(kb, path)
