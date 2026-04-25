"""Per-domain hyperparameter search spaces with encode/decode utilities."""

import numpy as np

# All search spaces have 4 continuous dimensions:
#   [log10_lr, size_param, dropout, batch_size]
# log10_lr: mapped from lr via log10(lr)
# size_param: num_filters (CNN) or hidden_size (MLP/LSTM), rounded to int
# dropout: used directly
# batch_size: decoded to {32, 64} via threshold at 48

SEARCH_SPACES = {
    "cnn": {
        "bounds": np.array([[-4.0, -2.0], [16.0, 64.0], [0.1, 0.5], [32.0, 64.0]]),
        "param_names": ["log10_lr", "num_filters", "dropout", "batch_size"],
    },
    "mlp": {
        "bounds": np.array([[-4.0, -2.0], [64.0, 256.0], [0.1, 0.5], [32.0, 64.0]]),
        "param_names": ["log10_lr", "hidden_size", "dropout", "batch_size"],
    },
    "lstm": {
        "bounds": np.array([[-4.0, -2.0], [64.0, 256.0], [0.1, 0.5], [32.0, 64.0]]),
        "param_names": ["log10_lr", "hidden_size", "dropout", "batch_size"],
    },
}


def get_bounds(model_name):
    """Return a fresh copy of the bounds array for the given model type."""
    return SEARCH_SPACES[model_name]["bounds"].copy()


def decode_config(vector, model_name):
    """Convert a continuous 4D vector into a hyperparameter dict."""
    config = {}
    config["lr"] = 10 ** float(vector[0])

    if model_name == "cnn":
        config["num_filters"] = max(4, int(round(vector[1])))
    else:
        config["hidden_size"] = max(8, int(round(vector[1])))

    config["dropout"] = float(np.clip(vector[2], 0.0, 0.9))
    config["batch_size"] = 32 if vector[3] < 48.0 else 64
    return config


def encode_config(config, model_name):
    """Convert a hyperparameter dict to a continuous 4D vector."""
    vec = np.zeros(4)
    vec[0] = np.log10(max(config["lr"], 1e-8))

    if model_name == "cnn":
        vec[1] = float(config["num_filters"])
    else:
        vec[1] = float(config["hidden_size"])

    vec[2] = float(config["dropout"])
    vec[3] = float(config["batch_size"])
    return vec
