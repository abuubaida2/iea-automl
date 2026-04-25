"""Matplotlib/Seaborn plots: per-dataset Pareto front and summary dashboard."""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from config import OUTPUT_PLOTS_DIR


def _ensure_output_dir():
    os.makedirs(OUTPUT_PLOTS_DIR, exist_ok=True)


def save_pareto_plot(dataset_name, all_trials, pareto_trials):
    """
    Per-dataset Pareto plot: scatter of all trials (x=energy, y=accuracy),
    Pareto-optimal points highlighted in red, non-Pareto in grey.
    """
    _ensure_output_dir()

    if not all_trials:
        return

    fig, ax = plt.subplots(figsize=(8, 6))

    # All trials in grey
    all_energy = [t["energy_kwh"] for t in all_trials]
    all_acc = [t["val_accuracy"] for t in all_trials]
    ax.scatter(all_energy, all_acc, c="grey", alpha=0.5, label="All trials", s=40)

    # Pareto front in red with annotations
    if pareto_trials:
        pareto_energy = [t["energy_kwh"] for t in pareto_trials]
        pareto_acc = [t["val_accuracy"] for t in pareto_trials]
        ax.scatter(
            pareto_energy, pareto_acc, c="red", s=80, zorder=5, label="Pareto-optimal"
        )

        # Connect Pareto points sorted by energy
        sorted_pairs = sorted(zip(pareto_energy, pareto_acc))
        ax.plot(
            [p[0] for p in sorted_pairs],
            [p[1] for p in sorted_pairs],
            c="red", linestyle="--", alpha=0.7,
        )

        # Annotate the best accuracy point
        best = max(pareto_trials, key=lambda t: t["val_accuracy"])
        ax.annotate(
            f"acc={best['val_accuracy']:.3f}",
            xy=(best["energy_kwh"], best["val_accuracy"]),
            xytext=(10, 10), textcoords="offset points",
            fontsize=8, color="red",
            arrowprops=dict(arrowstyle="->", color="red", lw=0.8),
        )

    ax.set_xlabel("Energy (kWh)")
    ax.set_ylabel("Validation Accuracy")
    ax.set_title(f"Pareto Front — {dataset_name}")
    ax.legend()
    ax.grid(True, alpha=0.3)

    path = os.path.join(OUTPUT_PLOTS_DIR, f"pareto_{dataset_name}.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {path}")


def generate_summary_dashboard(all_results):
    """
    Summary dashboard: 2x2 grid of subplots, one per dataset.
    Each subplot shows all trial points colored by train_time_sec,
    with Pareto front line overlaid.
    """
    _ensure_output_dir()

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

    dataset_names = list(all_results.keys())

    for idx in range(4):
        ax = axes[idx]
        if idx >= len(dataset_names):
            ax.set_visible(False)
            continue

        dataset_name = dataset_names[idx]
        data = all_results[dataset_name]
        trials = data["all"]
        pareto = data["pareto"]

        if not trials:
            ax.set_title(f"{dataset_name} — No trials")
            continue

        energy = [t["energy_kwh"] for t in trials]
        acc = [t["val_accuracy"] for t in trials]
        times = [t["train_time_sec"] for t in trials]

        sc = ax.scatter(energy, acc, c=times, cmap="viridis", s=40, alpha=0.7)
        plt.colorbar(sc, ax=ax, label="Train time (s)")

        if pareto:
            pareto_energy = [t["energy_kwh"] for t in pareto]
            pareto_acc = [t["val_accuracy"] for t in pareto]
            sorted_pairs = sorted(zip(pareto_energy, pareto_acc))
            ax.plot(
                [p[0] for p in sorted_pairs],
                [p[1] for p in sorted_pairs],
                c="red", linewidth=2, marker="o", markersize=6, label="Pareto front",
            )
            ax.legend(fontsize=8)

        best_acc = max(acc)
        ax.set_title(f"{dataset_name} (best acc: {best_acc:.3f})")
        ax.set_xlabel("Energy (kWh)")
        ax.set_ylabel("Val Accuracy")
        ax.grid(True, alpha=0.3)

    fig.suptitle(
        "IEA-AutoML: Energy vs Accuracy Summary", fontsize=14, fontweight="bold"
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])

    path = os.path.join(OUTPUT_PLOTS_DIR, "summary_dashboard.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {path}")
