"""Pareto front computation. Reuses NSGA-II dominance logic (C1)."""

import numpy as np
from optimization.nsga2 import fast_non_dominated_sort


def compute_pareto_front(trial_results):
    """
    C1: Compute Pareto-optimal configurations from trial results.
    Objectives: maximize val_accuracy, minimize energy_kwh, minimize train_time_sec.

    Returns list of Pareto-optimal trial result dicts.
    """
    if not trial_results:
        return []

    # Convert to minimization objectives: negate accuracy
    objectives = np.array([
        [-r["val_accuracy"], r["energy_kwh"], r["train_time_sec"]]
        for r in trial_results
    ])

    fronts = fast_non_dominated_sort(objectives)
    pareto_indices = fronts[0] if fronts else []

    print(
        f"[C1] Pareto front: {len(pareto_indices)} configs selected "
        f"from {len(trial_results)} trials"
    )

    return [trial_results[i] for i in pareto_indices]
