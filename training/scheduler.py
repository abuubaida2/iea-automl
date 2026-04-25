"""Sequential trial scheduler with resource logging."""


def log_trial(trial_num, total_trials, dataset_name, model_name, result):
    """Log a completed trial to console."""
    print(
        f"[Trial {trial_num}/{total_trials}] {dataset_name}/{model_name} "
        f"acc={result['val_accuracy']:.3f} "
        f"energy={result.get('energy_kwh', 0):.6f}kWh "
        f"time={result['train_time_sec']:.1f}s"
    )


def log_pruned(config, predicted_metrics):
    """C3: Log a pruned configuration."""
    if isinstance(predicted_metrics, dict):
        print(
            f"[C3] PRUNED config {config} — predicted "
            f"acc={predicted_metrics.get('val_accuracy', 0.0):.3f}, "
            f"energy={predicted_metrics.get('energy_kwh', 0.0):.2e}kWh, "
            f"time={predicted_metrics.get('train_time_sec', 0.0):.1f}s"
        )
        return

    print(f"[C3] PRUNED config {config} — predicted acc={predicted_metrics:.3f} < 0.40")


def log_early_stop(epoch, max_epochs, dataset_name, model_name):
    """C4: Log early stopping."""
    print(f"[C4] Early stop at epoch {epoch}/{max_epochs} for {dataset_name}/{model_name}")


def log_search_space_reduction(param, removed_range):
    """C4: Log search space reduction."""
    print(
        f"[C4] Pruning hyperparameter range {param}={removed_range} "
        f"— all samples below threshold"
    )
