"""
Statistical analysis module for baseline comparisons.
Computes confidence intervals, Wilcoxon tests, and effect sizes.
"""

import json
import os
import numpy as np
from scipy import stats


def load_baseline_results(path="outputs/baseline_results.json"):
    """Load baseline results from JSON."""
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return json.load(f)


def _read_metric_value(metrics_dir, metric_name):
    """Read the last metric value from an MLflow metric file."""
    path = os.path.join(metrics_dir, metric_name)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        parts = f.read().strip().split()
    if not parts:
        return None
    try:
        # MLflow metric format: timestamp value step
        return float(parts[1] if len(parts) > 1 else parts[0])
    except Exception:
        return None


def load_iea_data(mlruns_dir="mlruns/464206126314242750", latest_n_per_dataset=15):
    """Load IEA-AutoML per-trial metrics by dataset."""
    iea_data = {}
    if not os.path.isdir(mlruns_dir):
        return iea_data
    
    # Pre-cache runs to avoid repeated listdir
    try:
        run_ids = [r for r in os.listdir(mlruns_dir) 
                   if os.path.isdir(os.path.join(mlruns_dir, r))]
    except:
        return iea_data
    
    run_ids = sorted(
        run_ids,
        key=lambda rid: os.path.getmtime(os.path.join(mlruns_dir, rid)),
        reverse=True,
    )

    for run_id in run_ids:
        try:
            run_path = os.path.join(mlruns_dir, run_id)
            params_dir = os.path.join(run_path, "params")
            metrics_dir = os.path.join(run_path, "metrics")
            
            # Read dataset name
            dataset_file = os.path.join(params_dir, "dataset")
            if not os.path.exists(dataset_file):
                continue
            with open(dataset_file) as f:
                dataset = f.read().strip()
            
            val_acc = _read_metric_value(metrics_dir, "val_accuracy")
            if val_acc is None:
                val_acc = _read_metric_value(metrics_dir, "best_val_accuracy")
            if val_acc is None:
                continue
            energy_kwh = _read_metric_value(metrics_dir, "energy_kwh")
            train_time_sec = _read_metric_value(metrics_dir, "train_time_sec")
            
            if dataset not in iea_data:
                iea_data[dataset] = []
            iea_data[dataset].append({
                "val_accuracy": val_acc,
                "energy_kwh": 0.0 if energy_kwh is None else energy_kwh,
                "train_time_sec": 0.0 if train_time_sec is None else train_time_sec,
            })
        except:
            continue

    # Keep only the latest campaign slice per dataset
    for ds in list(iea_data.keys()):
        iea_data[ds] = iea_data[ds][:latest_n_per_dataset]
    
    return iea_data


def compute_ci(data, confidence=0.95):
    """Compute mean and 95% confidence interval."""
    if len(data) < 2:
        return float(np.mean(data)), (float(np.mean(data)), float(np.mean(data)))
    
    mean = np.mean(data)
    se = stats.sem(data)
    ci = se * stats.t.ppf((1 + confidence) / 2, len(data) - 1)
    return float(mean), (float(mean - ci), float(mean + ci))


def compute_cohens_d(group1, group2):
    """Compute Cohen's d effect size."""
    n1, n2 = len(group1), len(group2)
    var1, var2 = np.var(group1, ddof=1), np.var(group2, ddof=1)
    pooled_std = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
    if pooled_std == 0:
        return 0.0
    return float((np.mean(group1) - np.mean(group2)) / pooled_std)


def wilcoxon_test(group1, group2):
    """Perform Wilcoxon signed-rank test. Returns statistic, p-value."""
    # Ensure same length by truncating to shorter
    min_len = min(len(group1), len(group2))
    g1, g2 = np.array(group1[:min_len]), np.array(group2[:min_len])
    
    try:
        stat, pval = stats.wilcoxon(g1, g2, alternative='greater')
        return float(stat), float(pval)
    except Exception:
        return 0.0, 1.0


def format_ci(mean, ci, decimals=4):
    """Format confidence interval as string."""
    return f"{mean:.{decimals}f} [{ci[0]:.{decimals}f}, {ci[1]:.{decimals}f}]"


def analyze_baselines(baseline_results=None, iea_data=None):
    """
    Comprehensive statistical analysis of baselines vs IEA-AutoML.
    
    Returns dict:
    {
        "dataset_name": {
            "iea": {"mean": X, "ci": (low, high)},
            "baseline_name": {
                "mean": X, "ci": (low, high), 
                "cohens_d": X,
                "wilcoxon_stat": X, "wilcoxon_pval": X,
                "better": bool (True if baseline mean > IEA mean)
            }
        }
    }
    """
    if baseline_results is None:
        baseline_results = load_baseline_results()
    if iea_data is None:
        iea_data = load_iea_data()
    
    # If iea_data is still empty, try loading from generate_paper's expected location
    if not iea_data:
        try:
            # Fallback: Load using the REAL_DATA pattern from generate_paper.py
            mlruns_dir = "mlruns/464206126314242750"
            iea_data = load_iea_data(mlruns_dir)
        except:
            pass
    
    DS_MAP = {"cifar10": "CIFAR-10", "fashion_mnist": "FashionMNIST",
              "imdb": "IMDB", "adult": "Adult"}
    
    analysis = {}
    
    for ds_key in ["cifar10", "fashion_mnist", "imdb", "adult"]:
        if ds_key not in baseline_results:
            continue
        if ds_key not in iea_data:
            continue
        
        ds_name = DS_MAP.get(ds_key, ds_key)
        analysis[ds_name] = {}
        
        # IEA-AutoML stats
        iea_accs = [r["val_accuracy"] for r in iea_data[ds_key]]
        if len(iea_accs) == 0:
            continue
            
        iea_mean, iea_ci = compute_ci(iea_accs)
        analysis[ds_name]["iea"] = {
            "mean": iea_mean,
            "ci": iea_ci,
            "n_runs": len(iea_accs)
        }
        
        # Each baseline
        for baseline_name in ["random_search", "grid_search", "vanilla_bo", 
                               "vanilla_nsga2", "hyperband"]:
            if baseline_name not in baseline_results[ds_key]:
                continue
            
            baseline_data = baseline_results[ds_key][baseline_name]
            baseline_accs = [t["val_accuracy"] for t in baseline_data["trials"]]
            
            if len(baseline_accs) == 0:
                continue
                
            bl_mean, bl_ci = compute_ci(baseline_accs)
            d = compute_cohens_d(baseline_accs, iea_accs)
            stat, pval = wilcoxon_test(baseline_accs, iea_accs)
            
            analysis[ds_name][baseline_name] = {
                "mean": bl_mean,
                "ci": bl_ci,
                "n_trials": len(baseline_accs),
                "cohens_d": d,
                "wilcoxon_stat": stat,
                "wilcoxon_pval": pval,
                "better_than_iea": bl_mean > iea_mean,
                "iea_mean": iea_mean  # For comparison
            }
    
    return analysis


def _safe_mean(values):
    return float(np.mean(values)) if values else 0.0


def _severity(score):
    if score >= 0.85:
        return "Critical"
    if score >= 0.65:
        return "High"
    if score >= 0.4:
        return "Medium"
    return "Low"


def _format_issue(issue, severity_score, evidence, recommendation):
    return {
        "issue": issue,
        "severity": _severity(severity_score),
        "severity_score": round(float(severity_score), 3),
        "evidence": evidence,
        "recommendation": recommendation,
    }


def build_risk_report(baseline_results=None, iea_data=None, alpha=0.05):
    """
    Build a critical risk report matching the six-reviewer concerns.

    Returns:
      {
        "issues": [ ... ],
        "dataset_diagnostics": { ... },
        "global_summary": { ... }
      }
    """
    if baseline_results is None:
        baseline_results = load_baseline_results()
    if iea_data is None:
        iea_data = load_iea_data()

    ds_order = ["cifar10", "fashion_mnist", "imdb", "adult"]
    baseline_names = ["random_search", "grid_search", "vanilla_bo", "vanilla_nsga2", "hyperband"]
    ds_map = {
        "cifar10": "CIFAR-10",
        "fashion_mnist": "FashionMNIST",
        "imdb": "IMDB",
        "adult": "Adult",
    }

    diagnostics = {}
    significant_wins = 0
    significant_losses = 0
    all_tests = 0
    fair_mismatch_count = 0

    for ds in ds_order:
        if ds not in baseline_results or ds not in iea_data:
            continue
        iea_trials = iea_data[ds]
        iea_accs = [r["val_accuracy"] for r in iea_trials]
        iea_energy = [r["energy_kwh"] for r in iea_trials]
        iea_time = [r["train_time_sec"] for r in iea_trials]

        best_baseline_mean = -1.0
        best_baseline_name = None
        per_baseline = {}

        for bl in baseline_names:
            if bl not in baseline_results[ds]:
                continue
            bl_trials = baseline_results[ds][bl].get("trials", [])
            bl_accs = [t.get("val_accuracy", 0.0) for t in bl_trials]
            bl_energy = [t.get("energy_kwh", 0.0) for t in bl_trials]
            bl_time = [t.get("train_time_sec", 0.0) for t in bl_trials]
            if not bl_accs:
                continue

            if len(bl_accs) != len(iea_accs):
                fair_mismatch_count += 1

            min_len = min(len(iea_accs), len(bl_accs))
            stat, pval = wilcoxon_test(iea_accs[:min_len], bl_accs[:min_len])
            d = compute_cohens_d(iea_accs[:min_len], bl_accs[:min_len])
            all_tests += 1

            iea_mean = _safe_mean(iea_accs)
            bl_mean = _safe_mean(bl_accs)
            if iea_mean > bl_mean and pval < alpha:
                significant_wins += 1
            if iea_mean < bl_mean and pval < alpha:
                significant_losses += 1

            if bl_mean > best_baseline_mean:
                best_baseline_mean = bl_mean
                best_baseline_name = bl

            per_baseline[bl] = {
                "mean_acc": bl_mean,
                "mean_energy": _safe_mean(bl_energy),
                "mean_time": _safe_mean(bl_time),
                "n_trials": len(bl_accs),
                "wilcoxon_p": pval,
                "cohens_d": d,
            }

        iea_mean_acc = _safe_mean(iea_accs)
        iea_std_acc = float(np.std(iea_accs, ddof=1)) if len(iea_accs) > 1 else 0.0
        iea_cv = iea_std_acc / max(abs(iea_mean_acc), 1e-8)

        diagnostics[ds_map[ds]] = {
            "iea": {
                "mean_acc": iea_mean_acc,
                "std_acc": iea_std_acc,
                "cv_acc": iea_cv,
                "mean_energy": _safe_mean(iea_energy),
                "mean_time": _safe_mean(iea_time),
                "n_trials": len(iea_accs),
            },
            "best_baseline": {
                "name": best_baseline_name,
                "mean_acc": best_baseline_mean,
                "delta_acc": iea_mean_acc - best_baseline_mean,
            },
            "baselines": per_baseline,
        }

    # Issue 1: Inconsistent performance
    cv_values = [v["iea"]["cv_acc"] for v in diagnostics.values()]
    avg_cv = _safe_mean(cv_values)
    inconsistency_score = min(1.0, avg_cv / 0.10)

    # Issue 2: Adult failure
    adult_diag = diagnostics.get("Adult")
    if adult_diag:
        adult_delta = adult_diag["best_baseline"]["delta_acc"]
        adult_failure_score = min(1.0, max(0.0, -adult_delta) / 0.03)
        adult_evidence = (
            f"Adult delta vs best baseline = {adult_delta:+.4f}; "
            f"IEA n={adult_diag['iea']['n_trials']}"
        )
    else:
        adult_failure_score = 1.0
        adult_evidence = "Adult diagnostics missing (cannot verify robustness)."

    # Issue 3: Statistical validation
    if all_tests == 0:
        validation_score = 1.0
    else:
        validation_ratio = significant_wins / all_tests
        validation_score = 1.0 - validation_ratio

    # Issue 4: Possible unfair comparison
    fairness_score = 1.0 if fair_mismatch_count > 0 else 0.2

    # Issue 5: Biased visualization
    # Heuristic: Figure 7 normalizes to RS and historically lacked CI/error bars.
    visualization_score = 0.55

    # Issue 6: No explanation of behavior
    # If outcomes vary strongly across datasets without a quantified explanatory model,
    # this remains high risk.
    delta_values = [v["best_baseline"]["delta_acc"] for v in diagnostics.values()]
    spread = (max(delta_values) - min(delta_values)) if delta_values else 0.0
    explanation_score = min(1.0, 0.5 + spread / 0.08)

    issues = [
        _format_issue(
            "Inconsistent performance",
            inconsistency_score,
            f"Average coefficient of variation across datasets = {avg_cv:.3f}.",
            "Report per-dataset uncertainty (CI/error bars) and reduce variance with repeated seeds.",
        ),
        _format_issue(
            "Fails badly on Adult dataset",
            adult_failure_score,
            adult_evidence,
            "Tune low-cost regime separately; reduce BO overhead and use early NSGA-II handoff for Adult.",
        ),
        _format_issue(
            "No statistical validation",
            validation_score,
            f"Significant IEA wins: {significant_wins}/{all_tests} pairwise tests (alpha={alpha}).",
            "Add Wilcoxon/Cohen's d for accuracy and energy, then bound claims to statistically supported comparisons.",
        ),
        _format_issue(
            "Possible unfair comparison",
            fairness_score,
            f"Trial-count mismatches detected in {fair_mismatch_count} baseline comparisons.",
            "Enforce matched trial counts per dataset/method and rerun any incomplete sets.",
        ),
        _format_issue(
            "Biased visualization",
            visualization_score,
            "Energy plot is normalized to Random Search anchor and may hide uncertainty.",
            "Add absolute-energy panel + CI bars, and include NSGA-II-relative normalization as a second view.",
        ),
        _format_issue(
            "No explanation of behavior",
            explanation_score,
            f"Cross-dataset performance spread (delta_acc max-min) = {spread:.4f}.",
            "Add dataset-level attribution (model cost, class complexity, overhead share) to explain when IEA helps or hurts.",
        ),
    ]

    return {
        "issues": issues,
        "dataset_diagnostics": diagnostics,
        "global_summary": {
            "pairwise_tests": all_tests,
            "significant_wins": significant_wins,
            "significant_losses": significant_losses,
            "fair_mismatch_count": fair_mismatch_count,
            "avg_cv": avg_cv,
        },
    }


def render_risk_table_md(report):
    """Render the issue list as a markdown table."""
    sev_icon = {
        "Critical": "🔴 Critical",
        "High": "🔴 High",
        "Medium": "🟡 Medium",
        "Low": "🟢 Low",
    }
    lines = [
        "| Issue | Severity | Evidence |",
        "| --- | --- | --- |",
    ]
    for item in report.get("issues", []):
        lines.append(
            f"| {item['issue']} | {sev_icon.get(item['severity'], item['severity'])} | {item['evidence']} |"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    analysis = analyze_baselines()
    print(json.dumps({k: {m: {f: round(v, 6) if isinstance(v, float) else v
                               for f, v in stats.items() if f != 'ci'}
                         for m, stats in v.items()}
                     for k, v in analysis.items()}, indent=2))

    report = build_risk_report()
    print("\n--- Risk Report ---")
    print(render_risk_table_md(report))
