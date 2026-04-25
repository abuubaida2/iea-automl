"""
Run five baseline HPO methods on all four datasets with real energy measurement.

Baselines (each gets the SAME 15-trial budget as IEA-AutoML):
  1. Random Search   – sample uniformly at random
  2. Grid Search     – fixed grid over the 4D space
  3. Vanilla BO      – GP + EI, no surrogate pruning / meta-learning / NSGA-II
  4. Vanilla NSGA-II – bare NSGA-II, no BO warm-start / surrogate / KB
  5. Hyperband       – successive-halving style early-stop bracket

Energy is measured per-trial via CodeCarbon (same EnergyProfiler as main.py).
Results are saved to  outputs/baseline_results.json  for paper generation.
"""

import os, json, time, random, itertools
import numpy as np
import torch

from config import (
    RANDOM_SEED, MAX_EPOCHS, PATIENCE, DATASET_MODEL_PAIRS,
)
from data import load_dataset
from models.cnn import SimpleCNN
from models.mlp import SimpleMLP
from models.lstm import BiLSTMClassifier
from optimization.search_space import get_bounds, decode_config
from optimization.bayesian_opt import BayesianOptimizer
from optimization.nsga2 import generate_offspring, nsga2_step
from training.trainer import train_model
from profiling.energy_profiler import EnergyProfiler

TOTAL_BUDGET = 15          # same as IEA-AutoML (5 BO + 10 NSGA-II)
OUTPUT_PATH = "outputs/baseline_results.json"

# ── helpers ────────────────────────────────────────────────────────────────

def set_seeds(seed=RANDOM_SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_model(model_name, config, input_info):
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


def evaluate_config(model_name, config, input_info, train_ds, val_ds,
                    max_epochs=MAX_EPOCHS, patience=PATIENCE):
    """Train one config and measure energy. Returns result dict."""
    model = build_model(model_name, config, input_info)
    with EnergyProfiler() as ep:
        result = train_model(
            model, train_ds, val_ds,
            lr=config["lr"], batch_size=config["batch_size"],
            max_epochs=max_epochs, patience=patience,
        )
    result["energy_kwh"] = ep.energy_kwh
    result["energy_joules"] = ep.energy_joules
    result["config"] = {k: (int(v) if isinstance(v, (np.integer,)) else
                            float(v) if isinstance(v, (np.floating, float)) else v)
                        for k, v in config.items()}
    return result


# ── 1. Random Search ──────────────────────────────────────────────────────

def random_search(model_name, bounds, input_info, train_ds, val_ds, budget):
    rng = np.random.RandomState(RANDOM_SEED)
    results = []
    for i in range(budget):
        vec = rng.uniform(bounds[:, 0], bounds[:, 1])
        config = decode_config(vec, model_name)
        r = evaluate_config(model_name, config, input_info, train_ds, val_ds)
        r["trial"] = i
        results.append(r)
        print(f"    RS trial {i+1}/{budget}  acc={r['val_accuracy']:.4f}  "
              f"energy={r['energy_kwh']:.2e} kWh  time={r['train_time_sec']:.2f}s")
    return results


# ── 2. Grid Search ────────────────────────────────────────────────────────

def grid_search(model_name, bounds, input_info, train_ds, val_ds, budget):
    # 2 levels per dim → 16 grid points; take first `budget` in random order
    levels_per_dim = 2
    ticks = []
    for d in range(bounds.shape[0]):
        lo, hi = bounds[d]
        ticks.append(np.linspace(lo, hi, levels_per_dim + 1)[::levels_per_dim])  # [lo, hi]
    # full factorial → up to 16 points
    grid = list(itertools.product(*ticks))
    rng = np.random.RandomState(RANDOM_SEED)
    rng.shuffle(grid)
    grid = grid[:budget]
    results = []
    for i, vec in enumerate(grid):
        vec = np.array(vec)
        config = decode_config(vec, model_name)
        r = evaluate_config(model_name, config, input_info, train_ds, val_ds)
        r["trial"] = i
        results.append(r)
        print(f"    GS trial {i+1}/{budget}  acc={r['val_accuracy']:.4f}  "
              f"energy={r['energy_kwh']:.2e} kWh  time={r['train_time_sec']:.2f}s")
    return results


# ── 3. Vanilla BO ─────────────────────────────────────────────────────────

def vanilla_bo(model_name, bounds, input_info, train_ds, val_ds, budget):
    """GP + EI, no warm-start, no surrogate pruning, no NSGA-II."""
    bo = BayesianOptimizer(bounds, n_initial=min(3, budget))
    results = []
    for i in range(budget):
        vec = bo.suggest()
        vec = np.clip(vec, bounds[:, 0], bounds[:, 1])
        config = decode_config(vec, model_name)
        r = evaluate_config(model_name, config, input_info, train_ds, val_ds)
        r["trial"] = i
        results.append(r)
        bo.update(vec, r["val_accuracy"])
        print(f"    VBO trial {i+1}/{budget}  acc={r['val_accuracy']:.4f}  "
              f"energy={r['energy_kwh']:.2e} kWh  time={r['train_time_sec']:.2f}s")
    return results


# ── 4. Vanilla NSGA-II ────────────────────────────────────────────────────

def vanilla_nsga2(model_name, bounds, input_info, train_ds, val_ds, budget):
    """Pure NSGA-II, random initial population, no BO/surrogate/KB."""
    pop_size = min(6, budget)
    rng = np.random.RandomState(RANDOM_SEED)

    # random initial population
    pop_vecs = rng.uniform(bounds[:, 0], bounds[:, 1], size=(pop_size, bounds.shape[0]))
    pop_objs = []
    results = []
    trial_idx = 0

    for vec in pop_vecs:
        if trial_idx >= budget:
            break
        config = decode_config(vec, model_name)
        r = evaluate_config(model_name, config, input_info, train_ds, val_ds)
        r["trial"] = trial_idx
        results.append(r)
        pop_objs.append([-r["val_accuracy"], r["energy_kwh"], r["train_time_sec"]])
        trial_idx += 1
        print(f"    NSGA2 trial {trial_idx}/{budget}  acc={r['val_accuracy']:.4f}  "
              f"energy={r['energy_kwh']:.2e} kWh  time={r['train_time_sec']:.2f}s")

    pop_configs = pop_vecs[:trial_idx]
    pop_objectives = np.array(pop_objs)

    # generational loop
    while trial_idx < budget:
        offspring_vecs = generate_offspring(
            pop_configs, pop_objectives, bounds, n_offspring=1,
            rng=np.random.RandomState(RANDOM_SEED + trial_idx),
        )
        for vec in offspring_vecs:
            if trial_idx >= budget:
                break
            vec = np.clip(vec, bounds[:, 0], bounds[:, 1])
            config = decode_config(vec, model_name)
            r = evaluate_config(model_name, config, input_info, train_ds, val_ds)
            r["trial"] = trial_idx
            results.append(r)
            off_obj = np.array([[-r["val_accuracy"], r["energy_kwh"], r["train_time_sec"]]])
            pop_configs, pop_objectives = nsga2_step(
                pop_configs, pop_objectives, vec.reshape(1, -1), off_obj, pop_size=pop_size,
            )
            trial_idx += 1
            print(f"    NSGA2 trial {trial_idx}/{budget}  acc={r['val_accuracy']:.4f}  "
                  f"energy={r['energy_kwh']:.2e} kWh  time={r['train_time_sec']:.2f}s")
    return results


# ── 5. Hyperband ──────────────────────────────────────────────────────────

def hyperband(model_name, bounds, input_info, train_ds, val_ds, budget):
    """
    Simplified successive-halving (one Hyperband bracket):
      Rung 0: train MAX_EPOCHS=1 on `budget` random configs
      Rung 1: keep top-50%, train MAX_EPOCHS=3
      Rung 2: keep top-50%, train MAX_EPOCHS=5
    Total evaluated ≈ budget + budget/2 + budget/4 ≈ 1.75*budget model trains,
    but only `budget` unique configs, so total *full* energy is realistic.
    We track total energy across all rungs per config.
    """
    rng = np.random.RandomState(RANDOM_SEED)
    configs_vecs = [rng.uniform(bounds[:, 0], bounds[:, 1]) for _ in range(budget)]

    rungs = [(1, 1), (3, PATIENCE), (MAX_EPOCHS, PATIENCE)]
    active_indices = list(range(budget))
    config_energy = {i: 0.0 for i in range(budget)}
    config_time = {i: 0.0 for i in range(budget)}
    config_acc = {i: 0.0 for i in range(budget)}
    config_cfgs = {}

    for rung_idx, (epochs, pat) in enumerate(rungs):
        n_active = len(active_indices)
        print(f"    Hyperband rung {rung_idx} (epochs={epochs}): {n_active} configs")
        rung_results = []
        for idx in active_indices:
            vec = configs_vecs[idx]
            config = decode_config(vec, model_name)
            config_cfgs[idx] = config
            r = evaluate_config(model_name, config, input_info, train_ds, val_ds,
                                max_epochs=epochs, patience=pat)
            config_energy[idx] += r["energy_kwh"]
            config_time[idx] += r["train_time_sec"]
            config_acc[idx] = r["val_accuracy"]
            rung_results.append((idx, r["val_accuracy"]))

        # keep top 50% for next rung
        rung_results.sort(key=lambda x: x[1], reverse=True)
        n_keep = max(1, len(rung_results) // 2)
        active_indices = [idx for idx, _ in rung_results[:n_keep]]

    # Assemble results for all configs that were ever evaluated
    results = []
    for i in range(budget):
        results.append({
            "val_accuracy": config_acc[i],
            "energy_kwh": config_energy[i],
            "energy_joules": config_energy[i] * 3_600_000,
            "train_time_sec": config_time[i],
            "trial": i,
            "config": {k: (int(v) if isinstance(v, (np.integer,)) else
                           float(v) if isinstance(v, (np.floating, float)) else v)
                       for k, v in config_cfgs.get(i, {}).items()},
        })
        print(f"    HB config {i+1}/{budget}  acc={config_acc[i]:.4f}  "
              f"total_energy={config_energy[i]:.2e} kWh  total_time={config_time[i]:.2f}s")
    return results


# ── Main runner ───────────────────────────────────────────────────────────

BASELINES = {
    "random_search": random_search,
    "grid_search":   grid_search,
    "vanilla_bo":    vanilla_bo,
    "vanilla_nsga2": vanilla_nsga2,
    "hyperband":     hyperband,
}

def make_serialisable(obj):
    """Strip non-serialisable numpy types for JSON."""
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {k: make_serialisable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [make_serialisable(v) for v in obj]
    return obj

def main():
    set_seeds()
    os.makedirs("outputs", exist_ok=True)

    # Load existing results to support incremental runs
    all_results = {}
    if os.path.exists(OUTPUT_PATH):
        with open(OUTPUT_PATH) as f:
            all_results = json.load(f)
        print(f"Loaded existing results for: {list(all_results.keys())}")

    for dataset_name, model_name in DATASET_MODEL_PAIRS:
        if dataset_name in all_results and len(all_results[dataset_name]) == len(BASELINES):
            print(f"\n  Skipping {dataset_name} (already complete)")
            continue
        print(f"\n{'='*60}")
        print(f"Dataset: {dataset_name}  |  Model: {model_name}")
        print(f"{'='*60}")

        set_seeds()
        data = load_dataset(dataset_name)
        input_info = data["input_info"]
        bounds = get_bounds(model_name)

        ds_results = {}
        for bl_name, bl_func in BASELINES.items():
            print(f"\n  --- {bl_name} ({TOTAL_BUDGET} trials) ---")
            set_seeds()
            bounds_fresh = get_bounds(model_name)  # fresh bounds each baseline
            trials = bl_func(model_name, bounds_fresh, input_info,
                             data["train"], data["val"], TOTAL_BUDGET)

            accs = [t["val_accuracy"] for t in trials]
            energies = [t["energy_kwh"] for t in trials]
            times = [t["train_time_sec"] for t in trials]

            ds_results[bl_name] = {
                "trials": trials,
                "best_acc": float(max(accs)),
                "mean_acc": float(np.mean(accs)),
                "std_acc": float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0,
                "total_energy_kwh": float(sum(energies)),
                "mean_energy_kwh": float(np.mean(energies)),
                "total_time_sec": float(sum(times)),
                "mean_time_sec": float(np.mean(times)),
                "n_trials": len(trials),
            }
            print(f"  {bl_name}: best_acc={max(accs):.4f}  "
                  f"total_energy={sum(energies):.2e} kWh  "
                  f"total_time={sum(times):.1f}s")

        all_results[dataset_name] = ds_results

        # ── save incrementally after each dataset ──
        with open(OUTPUT_PATH, "w") as f:
            json.dump(make_serialisable(all_results), f, indent=2)
        print(f"  [saved incremental results to {OUTPUT_PATH}]")

    # ── final save ──
    with open(OUTPUT_PATH, "w") as f:
        json.dump(make_serialisable(all_results), f, indent=2)
    print(f"\n✓ Baseline results saved to {OUTPUT_PATH}")

    # ── summary table ──
    print("\n=== Baseline Summary ===")
    print(f"{'Dataset':<16} {'Baseline':<16} {'Best Acc':>10} {'Mean Acc':>10} "
          f"{'Total E(kWh)':>14} {'Total T(s)':>10}")
    print("-" * 80)
    for ds, baselines in all_results.items():
        for bl, stats in baselines.items():
            print(f"{ds:<16} {bl:<16} {stats['best_acc']:>10.4f} "
                  f"{stats['mean_acc']:>10.4f} {stats['total_energy_kwh']:>14.2e} "
                  f"{stats['total_time_sec']:>10.1f}")


if __name__ == "__main__":
    main()
