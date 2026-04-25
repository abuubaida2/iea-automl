"""
IEA-AutoML: Energy-Aware Multi-Objective Hyperparameter Optimization Framework.

Research contributions implemented:
  C1: Custom NSGA-II (nsga2.py)
  C2: Meta-learning warm-start (meta_kb.py)
  C3: Surrogate pruning (surrogate.py)
  C4: Adaptive search space reduction + early stopping (trainer.py, main loop)
  C5: Custom Bayesian Optimization with EI (bayesian_opt.py)

Run: python main.py
"""

import os
import random
import numpy as np
import torch
import mlflow
import pandas as pd
import hashlib
import json

from config import (
    RANDOM_SEED, BO_TRIALS, NSGA2_TRIALS, NSGA2_POP_SIZE,
    MIN_BO_TRIALS, MIN_NSGA2_TRIALS, PHASE_SWITCH_PATIENCE,
    PHASE_SWITCH_MIN_DELTA, MAX_EXTRA_SUGGESTIONS,
    KNOWLEDGE_BASE_PATH, MLFLOW_EXPERIMENT, DATASET_MODEL_PAIRS,
    DOMAIN_MAP, MAX_EPOCHS, SEARCH_SPACE_PRUNE_THRESHOLD,
    SEARCH_SPACE_PRUNE_AFTER, OUTPUT_PLOTS_DIR,
)
from data import load_dataset
from models.cnn import SimpleCNN
from models.mlp import SimpleMLP
from models.lstm import BiLSTMClassifier
from optimization.search_space import get_bounds, decode_config, encode_config
from optimization.bayesian_opt import BayesianOptimizer
from optimization.nsga2 import generate_offspring, nsga2_step
from optimization.surrogate import train_surrogate, should_prune, predict_objectives
from optimization.meta_kb import (
    load_knowledge_base, get_prior_objectives, append_trial,
)
from training.trainer import train_model
from training.scheduler import (
    log_trial, log_pruned, log_early_stop, log_search_space_reduction,
)
from profiling.energy_profiler import EnergyProfiler
from analysis.pareto import compute_pareto_front
from analysis.dashboard import save_pareto_plot, generate_summary_dashboard


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

BO_OBJECTIVE_WEIGHTS = np.array([0.55, 0.25, 0.20], dtype=float)

def set_seeds():
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)


def _result_to_objectives(result):
    """Return minimization-form objectives: [-accuracy, energy, time]."""
    return np.array([
        -result["val_accuracy"],
        result["energy_kwh"],
        result["train_time_sec"],
    ], dtype=float)


def _reference_objectives(trial_results, prior_objectives=None, candidate=None):
    """Assemble reference objectives used for normalization and pruning."""
    objs = []
    if prior_objectives is not None and len(prior_objectives) > 0:
        objs.append(np.asarray(prior_objectives, dtype=float))
    if trial_results:
        objs.append(np.array([_result_to_objectives(t) for t in trial_results], dtype=float))
    if candidate is not None:
        objs.append(np.atleast_2d(np.asarray(candidate, dtype=float)))
    if not objs:
        return np.zeros((0, 3), dtype=float)
    return np.vstack(objs)


def _scalarized_utility(objectives, reference_objectives):
    """Convert three minimization objectives into a single BO utility to maximize."""
    objectives = np.asarray(objectives, dtype=float)
    if reference_objectives is None or len(reference_objectives) == 0:
        return float(-np.dot(BO_OBJECTIVE_WEIGHTS, objectives))

    mins = np.min(reference_objectives, axis=0)
    maxs = np.max(reference_objectives, axis=0)
    spans = np.maximum(maxs - mins, 1e-8)
    normed = (objectives - mins) / spans
    return float(-np.dot(BO_OBJECTIVE_WEIGHTS, normed))


def _current_pareto_objectives(trial_results):
    """Return objectives of the current observed Pareto front."""
    if not trial_results:
        return np.zeros((0, 3), dtype=float)
    pareto_trials = compute_pareto_front(trial_results)
    if not pareto_trials:
        return np.zeros((0, 3), dtype=float)
    return np.array([_result_to_objectives(t) for t in pareto_trials], dtype=float)


def build_model(model_name, config, input_info):
    """Instantiate a PyTorch model from name, config dict, and dataset info."""
    if model_name == "cnn":
        return SimpleCNN(
            in_channels=input_info["in_channels"],
            img_size=input_info["img_size"],
            num_classes=input_info["num_classes"],
            num_filters=config.get("num_filters", 32),
            dropout=config.get("dropout", 0.3),
        )
    elif model_name == "mlp":
        return SimpleMLP(
            input_dim=input_info["input_dim"],
            num_classes=input_info["num_classes"],
            hidden_size=config.get("hidden_size", 128),
            dropout=config.get("dropout", 0.3),
        )
    elif model_name == "lstm":
        return BiLSTMClassifier(
            vocab_size=input_info["vocab_size"],
            num_classes=input_info["num_classes"],
            hidden_size=config.get("hidden_size", 128),
            dropout=config.get("dropout", 0.3),
        )
    else:
        raise ValueError(f"Unknown model: {model_name}")


def cached_evaluate(dataset_name, model_name, config, input_info, data):
    cache_dir = "data_cache/states"
    os.makedirs(cache_dir, exist_ok=True)
    # create a stable hash for the configuration
    config_copy = {k: v for k, v in config.items() if not isinstance(v, (np.ndarray, torch.Tensor))}
    cache_key = hashlib.md5(f"{dataset_name}_{model_name}_{json.dumps(config_copy, sort_keys=True)}".encode('utf-8')).hexdigest()
    metrics_path = os.path.join(cache_dir, f"{cache_key}.json")
    model_path = os.path.join(cache_dir, f"{cache_key}.pt")

    if os.path.exists(metrics_path) and os.path.exists(model_path):
        print(f"[CACHE] Loading cached result for {dataset_name}/{model_name}")
        with open(metrics_path, "r") as f:
            result = json.load(f)
        return result

    model = build_model(model_name, config, input_info)
    with EnergyProfiler() as ep:
        result = train_model(
            model, data["train"], data["val"],
            lr=config["lr"], batch_size=config["batch_size"],
        )
    result["energy_kwh"] = ep.energy_kwh
    result["energy_joules"] = ep.energy_joules

    # Save state
    torch.save(model.state_dict(), model_path)
    with open(metrics_path, "w") as f:
        json.dump(result, f)

    return result


def adapt_search_space(bounds, trial_results, model_name):
    """
    C4: Shrink search space by removing ranges where ALL sampled configs
    produced val_accuracy below SEARCH_SPACE_PRUNE_THRESHOLD.
    """
    reductions = 0
    if len(trial_results) < SEARCH_SPACE_PRUNE_AFTER:
        return reductions

    vectors = np.array([t["vector"] for t in trial_results])
    accs = np.array([t["val_accuracy"] for t in trial_results])

    param_names = ["log10_lr", "size", "dropout", "batch_size"]

    for dim in range(bounds.shape[0]):
        lb, ub = bounds[dim]
        mid = (lb + ub) / 2.0

        # Check lower half
        lower_mask = vectors[:, dim] < mid
        if (np.sum(lower_mask) >= 3
                and np.all(accs[lower_mask] < SEARCH_SPACE_PRUNE_THRESHOLD)):
            old_lb = bounds[dim, 0]
            bounds[dim, 0] = mid
            log_search_space_reduction(
                param_names[dim], f"[{old_lb:.4f}, {mid:.4f}]"
            )
            reductions += 1

        # Check upper half
        upper_mask = vectors[:, dim] >= mid
        if (np.sum(upper_mask) >= 3
                and np.all(accs[upper_mask] < SEARCH_SPACE_PRUNE_THRESHOLD)):
            old_ub = bounds[dim, 1]
            bounds[dim, 1] = mid
            log_search_space_reduction(
                param_names[dim], f"[{mid:.4f}, {old_ub:.4f}]"
            )
            reductions += 1

    return reductions


def _mlflow_log_config(config, dataset_name, model_name, phase):
    """Log hyperparameters to MLflow, handling both CNN and MLP/LSTM keys."""
    mlflow.log_params({
        "lr": config["lr"],
        "dropout": config["dropout"],
        "batch_size": config["batch_size"],
        "dataset": dataset_name,
        "model": model_name,
        "phase": phase,
    })
    if "num_filters" in config:
        mlflow.log_param("num_filters", config["num_filters"])
    if "hidden_size" in config:
        mlflow.log_param("hidden_size", config["hidden_size"])


def print_summary_table(all_results):
    """Print the best Pareto-optimal configuration per dataset."""
    rows = []
    for dataset_name, data in all_results.items():
        pareto = data["pareto"]
        if not pareto:
            continue
        # Pick highest accuracy among Pareto front
        best = max(pareto, key=lambda t: t["val_accuracy"])
        cfg = best["config"]
        rows.append({
            "Dataset": dataset_name,
            "Model": best.get("model_name", ""),
            "LR": f"{cfg['lr']:.4f}",
            "Hidden/Filters": cfg.get("num_filters", cfg.get("hidden_size", "")),
            "Dropout": f"{cfg['dropout']:.2f}",
            "Batch": cfg["batch_size"],
            "Val_Acc": f"{best['val_accuracy']:.3f}",
            "Energy_kWh": f"{best['energy_kwh']:.6f}",
            "Energy_J": f"{best['energy_joules']:.1f}",
            "Time_s": f"{best['train_time_sec']:.1f}",
            "Phase": best.get("phase", ""),
        })

    print("\n=== IEA-AutoML: Best Pareto-Optimal Configuration Per Dataset ===\n")
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    print()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    set_seeds()
    os.makedirs(OUTPUT_PLOTS_DIR, exist_ok=True)

    mlflow.set_experiment(MLFLOW_EXPERIMENT)

    # C2: Load knowledge base
    kb = load_knowledge_base(KNOWLEDGE_BASE_PATH)
    initial_kb_size = len(kb)
    print(f"[C2] Loaded {initial_kb_size} prior trials from {KNOWLEDGE_BASE_PATH}")

    all_results = {}
    total_pruned = 0
    total_reductions = 0

    with mlflow.start_run(run_name="IEA-AutoML-Main"):

        for dataset_name, model_name in DATASET_MODEL_PAIRS:
            print(f"\n{'=' * 60}")
            print(f"Dataset: {dataset_name} | Model: {model_name}")
            print(f"{'=' * 60}")

            set_seeds()
            domain = DOMAIN_MAP[dataset_name]

            # Load and preprocess data
            print(f"  Loading {dataset_name}...")
            data = load_dataset(dataset_name)
            input_info = data["input_info"]

            # Get search space bounds (may be narrowed by C4)
            bounds = get_bounds(model_name)

            # C2: Warm-start from knowledge base using multi-objective utility
            kb_X, kb_obj = get_prior_objectives(kb, domain, model_name)
            prior_scores = np.array([
                _scalarized_utility(obj, kb_obj) for obj in kb_obj
            ]) if len(kb_obj) > 0 else np.array([])

            total_trials = BO_TRIALS + NSGA2_TRIALS
            max_bo_trials = max(MIN_BO_TRIALS, total_trials - MIN_NSGA2_TRIALS)
            bo = BayesianOptimizer(bounds, n_initial=max(1, MIN_BO_TRIALS - len(prior_scores)))
            if len(prior_scores) > 0:
                bo.warm_start(kb_X, prior_scores)

            trial_results = []
            surrogate_models = None
            trial_count = 0
            bo_phase_trials = 0
            bo_attempts = 0
            best_bo_utility = float(np.max(prior_scores)) if len(prior_scores) > 0 else -np.inf
            stalled_bo_trials = 0

            # ================================================================
            # Phase 1: Bayesian Optimization trials (C5)
            # ================================================================
            print(
                f"\n--- Phase 1: Bayesian Optimization "
                f"(adaptive, min={MIN_BO_TRIALS}, max={max_bo_trials}) ---"
            )

            while bo_phase_trials < max_bo_trials and trial_count < total_trials:
                bo_attempts += 1
                set_seeds()
                vector = bo.suggest()
                vector = np.clip(vector, bounds[:, 0], bounds[:, 1])
                config = decode_config(vector, model_name)
                current_pareto_obj = _current_pareto_objectives(trial_results)

                # C3: Surrogate pruning check
                if bo_phase_trials >= MIN_BO_TRIALS and surrogate_models is not None and should_prune(
                    vector, surrogate_models, pareto_objectives=current_pareto_obj
                ):
                    pred_obj = predict_objectives(vector, surrogate_models)
                    pred_metrics = {
                        "val_accuracy": -pred_obj[0],
                        "energy_kwh": pred_obj[1],
                        "train_time_sec": pred_obj[2],
                    }
                    log_pruned(config, pred_metrics)
                    total_pruned += 1
                    pred_score = _scalarized_utility(
                        pred_obj,
                        _reference_objectives(trial_results, kb_obj, candidate=pred_obj),
                    )
                    bo.update(vector, pred_score)
                    if pred_score > best_bo_utility + PHASE_SWITCH_MIN_DELTA:
                        best_bo_utility = pred_score
                        stalled_bo_trials = 0
                    else:
                        stalled_bo_trials += 1
                    if bo_attempts >= (max_bo_trials + MAX_EXTRA_SUGGESTIONS):
                        print(
                            f"[C3] BO pruning hit retry cap ({bo_attempts} attempts). "
                            "Switching early to NSGA-II."
                        )
                        break
                    continue
                else:
                    result = cached_evaluate(dataset_name, model_name, config, input_info, data)

                    with mlflow.start_run(
                        nested=True,
                        run_name=f"{dataset_name}_{model_name}_bo_{bo_phase_trials}",
                    ):
                        _mlflow_log_config(config, dataset_name, model_name, "bayesian")

                        mlflow.log_metrics({
                            "val_accuracy": result["val_accuracy"],
                            "energy_kwh": result["energy_kwh"],
                            "train_time_sec": result["train_time_sec"],
                            "energy_joules": result["energy_joules"],
                        })

                    # C4: Log early stopping
                    if result["stopped_epoch"] < MAX_EPOCHS:
                        log_early_stop(
                            result["stopped_epoch"], MAX_EPOCHS, dataset_name, model_name
                        )

                    trial_count += 1
                    bo_phase_trials += 1
                    trial_results.append({
                        "config": config,
                        "vector": vector.copy(),
                        "model_name": model_name,
                        "phase": "bayesian",
                        **result,
                    })

                    objective_vec = _result_to_objectives(result)
                    utility = _scalarized_utility(
                        objective_vec,
                        _reference_objectives(trial_results, kb_obj),
                    )

                    bo.update(vector, utility)
                    append_trial(kb, domain, model_name, config, result, KNOWLEDGE_BASE_PATH)
                    log_trial(trial_count, total_trials, dataset_name, model_name, result)

                    if utility > best_bo_utility + PHASE_SWITCH_MIN_DELTA:
                        best_bo_utility = utility
                        stalled_bo_trials = 0
                    else:
                        stalled_bo_trials += 1

                    # C3: Update surrogate after each completed trial
                    if len(trial_results) >= 2:
                        X_surr = np.array([t["vector"] for t in trial_results])
                        Y_surr = np.array([_result_to_objectives(t) for t in trial_results])
                        surrogate_models = train_surrogate(X_surr, Y_surr)

                    # C4: Adaptive search space reduction
                    total_reductions += adapt_search_space(
                        bounds, trial_results, model_name
                    )

                if (
                    bo_phase_trials >= MIN_BO_TRIALS
                    and stalled_bo_trials >= PHASE_SWITCH_PATIENCE
                ):
                    print(
                        f"[C5] Switching to NSGA-II after {bo_phase_trials} BO trials "
                        f"(utility stalled for {stalled_bo_trials} rounds)."
                    )
                    break

            # ================================================================
            # Phase 2: NSGA-II trials (C1)
            # ================================================================
            nsga2_trials = total_trials - trial_count
            print(f"\n--- Phase 2: NSGA-II ({nsga2_trials} trials remaining) ---")

            # Initialize NSGA-II population from BO results + KB entries
            nsga_configs_list = []
            nsga_objectives_list = []

            # Add completed BO trials
            for t in trial_results:
                nsga_configs_list.append(t["vector"])
                nsga_objectives_list.append([
                    -t["val_accuracy"], t["energy_kwh"], t["train_time_sec"]
                ])

            # C2: Add KB entries as population members
            if len(kb_X) > 0:
                for xi, oi in zip(kb_X, kb_obj):
                    # Avoid exact duplicates already added from BO
                    nsga_configs_list.append(xi)
                    nsga_objectives_list.append(oi)

            if len(nsga_configs_list) < 2:
                # Fallback: add random population members with neutral objectives
                rng_init = np.random.RandomState(RANDOM_SEED)
                for _ in range(NSGA2_POP_SIZE - len(nsga_configs_list)):
                    rand_vec = rng_init.uniform(bounds[:, 0], bounds[:, 1])
                    nsga_configs_list.append(rand_vec)
                    nsga_objectives_list.append([0.0, 0.001, 60.0])

            nsga_configs = np.array(nsga_configs_list)
            nsga_objectives = np.array(nsga_objectives_list)

            nsga2_done = 0
            nsga2_attempts = 0
            while nsga2_done < nsga2_trials and nsga2_attempts < (nsga2_trials + MAX_EXTRA_SUGGESTIONS):
                set_seeds()
                rng = np.random.RandomState(RANDOM_SEED + nsga2_attempts + 100)
                nsga2_attempts += 1

                # C1: Generate offspring via SBX + polynomial mutation
                offspring_vectors = generate_offspring(
                    nsga_configs, nsga_objectives, bounds, n_offspring=1, rng=rng
                )

                for vec in offspring_vectors:
                    vec = np.clip(vec, bounds[:, 0], bounds[:, 1])
                    config = decode_config(vec, model_name)

                    # C3: Surrogate pruning
                    force_eval = nsga2_attempts > (nsga2_trials + MAX_EXTRA_SUGGESTIONS // 2)
                    if (not force_eval) and surrogate_models is not None and should_prune(
                        vec, surrogate_models,
                        pareto_objectives=_current_pareto_objectives(trial_results),
                    ):
                        pred_obj = predict_objectives(vec, surrogate_models)
                        log_pruned(config, {
                            "val_accuracy": -pred_obj[0],
                            "energy_kwh": pred_obj[1],
                            "train_time_sec": pred_obj[2],
                        })
                        total_pruned += 1
                        continue

                    result = cached_evaluate(dataset_name, model_name, config, input_info, data)

                    with mlflow.start_run(
                        nested=True,
                        run_name=f"{dataset_name}_{model_name}_nsga2_{nsga2_done}",
                    ):
                        _mlflow_log_config(
                            config, dataset_name, model_name, "nsga2"
                        )

                        mlflow.log_metrics({
                            "val_accuracy": result["val_accuracy"],
                            "energy_kwh": result["energy_kwh"],
                            "train_time_sec": result["train_time_sec"],
                            "energy_joules": result["energy_joules"],
                        })

                    if result["stopped_epoch"] < MAX_EPOCHS:
                        log_early_stop(
                            result["stopped_epoch"], MAX_EPOCHS,
                            dataset_name, model_name,
                        )

                    trial_count += 1
                    nsga2_done += 1
                    trial_results.append({
                        "config": config,
                        "vector": vec.copy(),
                        "model_name": model_name,
                        "phase": "nsga2",
                        **result,
                    })

                    append_trial(
                        kb, domain, model_name, config, result, KNOWLEDGE_BASE_PATH
                    )
                    log_trial(
                        trial_count, total_trials, dataset_name, model_name, result
                    )

                    # C1: Incorporate offspring into NSGA-II population
                    offspring_obj = np.array([[
                        -result["val_accuracy"],
                        result["energy_kwh"],
                        result["train_time_sec"],
                    ]])
                    nsga_configs, nsga_objectives = nsga2_step(
                        nsga_configs, nsga_objectives,
                        vec.reshape(1, -1), offspring_obj,
                        pop_size=NSGA2_POP_SIZE,
                    )

                    # C3: Update surrogate
                    X_surr = np.array([t["vector"] for t in trial_results])
                    Y_surr = np.array([_result_to_objectives(t) for t in trial_results])
                    surrogate_models = train_surrogate(X_surr, Y_surr)

                    # C4: Adaptive search space reduction
                    total_reductions += adapt_search_space(
                        bounds, trial_results, model_name
                    )

            if nsga2_done < nsga2_trials:
                print(
                    f"[WARN] Completed {nsga2_done}/{nsga2_trials} NSGA-II evaluations "
                    f"after {nsga2_attempts} attempts."
                )

            # Compute Pareto front for this dataset
            pareto = compute_pareto_front(trial_results)
            all_results[dataset_name] = {"all": trial_results, "pareto": pareto}
            save_pareto_plot(dataset_name, trial_results, pareto)

    # Generate summary dashboard
    generate_summary_dashboard(all_results)

    # Print summary
    print_summary_table(all_results)

    final_kb_size = len(kb)
    print(f"[C2] Knowledge base updated: {initial_kb_size} prior entries -> {final_kb_size} entries")
    print(f"[C3] Total configs pruned by surrogate: {total_pruned}")
    print(f"[C4] Search space reductions applied: {total_reductions}")
    print(f"[C1] Pareto fronts computed for {len(all_results)} datasets")


if __name__ == "__main__":
    main()
