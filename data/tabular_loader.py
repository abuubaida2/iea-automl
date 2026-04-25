"""Tabular dataset loader: UCI Adult via sklearn fetch_openml."""

import numpy as np
import torch
from torch.utils.data import TensorDataset
from sklearn.datasets import fetch_openml
from sklearn.preprocessing import LabelEncoder, StandardScaler
from config import TRAIN_SAMPLES, VAL_SAMPLES, TEST_SAMPLES, RANDOM_SEED


def load_adult():
    """Load UCI Adult dataset, encode categoricals, scale numericals, and subset."""
    data = fetch_openml(name="adult", version=2, as_frame=True)
    X_df = data.data.copy()
    y_series = data.target

    # Encode target labels
    y = LabelEncoder().fit_transform(y_series.astype(str))

    # Encode categorical columns
    cat_cols = X_df.select_dtypes(include=["category", "object"]).columns
    for col in cat_cols:
        X_df[col] = LabelEncoder().fit_transform(X_df[col].astype(str))

    # Fill missing values and convert to float
    X_df = X_df.fillna(0)
    X = X_df.values.astype(np.float32)

    # Scale numerical features
    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    # Deterministic subset
    rng = np.random.RandomState(RANDOM_SEED)
    total = TRAIN_SAMPLES + VAL_SAMPLES + TEST_SAMPLES
    indices = rng.permutation(len(X))[:total]

    X_train = torch.tensor(X[indices[:TRAIN_SAMPLES]], dtype=torch.float32)
    y_train = torch.tensor(y[indices[:TRAIN_SAMPLES]], dtype=torch.long)
    X_val = torch.tensor(
        X[indices[TRAIN_SAMPLES : TRAIN_SAMPLES + VAL_SAMPLES]], dtype=torch.float32
    )
    y_val = torch.tensor(
        y[indices[TRAIN_SAMPLES : TRAIN_SAMPLES + VAL_SAMPLES]], dtype=torch.long
    )
    X_test = torch.tensor(
        X[indices[TRAIN_SAMPLES + VAL_SAMPLES : total]], dtype=torch.float32
    )
    y_test = torch.tensor(
        y[indices[TRAIN_SAMPLES + VAL_SAMPLES : total]], dtype=torch.long
    )

    train_set = TensorDataset(X_train, y_train)
    val_set = TensorDataset(X_val, y_val)
    test_set = TensorDataset(X_test, y_test)

    return {
        "train": train_set,
        "val": val_set,
        "test": test_set,
        "input_info": {
            "input_dim": X.shape[1],
            "num_classes": len(np.unique(y)),
        },
    }
