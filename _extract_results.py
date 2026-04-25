"""Extract real experiment results from MLflow runs for paper generation."""
import os, json
from collections import defaultdict

mlruns_dir = "mlruns/464206126314242750"
runs = []
for run_id in os.listdir(mlruns_dir):
    run_path = os.path.join(mlruns_dir, run_id)
    if not os.path.isdir(run_path):
        continue
    params_dir = os.path.join(run_path, "params")
    metrics_dir = os.path.join(run_path, "metrics")
    if not os.path.exists(params_dir) or not os.path.exists(metrics_dir):
        continue
    ds_file = os.path.join(params_dir, "dataset")
    if not os.path.exists(ds_file):
        continue
    r = {"run_id": run_id}
    for pf in os.listdir(params_dir):
        with open(os.path.join(params_dir, pf)) as f:
            r[pf] = f.read().strip()
    for mf in os.listdir(metrics_dir):
        with open(os.path.join(metrics_dir, mf)) as f:
            parts = f.read().strip().split()
            r[mf] = float(parts[1])
    runs.append(r)

print(f"Total runs loaded: {len(runs)}")

by_ds = defaultdict(list)
for r in runs:
    by_ds[r["dataset"]].append(r)

for ds in sorted(by_ds.keys()):
    rs = by_ds[ds]
    best = max(rs, key=lambda x: x["val_accuracy"])
    avg_acc = sum(r["val_accuracy"] for r in rs) / len(rs)
    avg_energy = sum(r["energy_kwh"] for r in rs) / len(rs)
    print(f"\n=== {ds} ({len(rs)} runs) ===")
    print(f"  Best acc: {best['val_accuracy']:.4f}")
    print(f"  Avg acc:  {avg_acc:.4f}")
    print(f"  Avg energy: {avg_energy:.6f} kWh")
    print(f"  Best config:")
    print(f"    lr={best['lr']}, dropout={best['dropout']}, batch={best['batch_size']}")
    print(f"    phase={best['phase']}")
    if "num_filters" in best:
        print(f"    num_filters={best['num_filters']}")
    if "hidden_size" in best:
        print(f"    hidden_size={best['hidden_size']}")
    print(f"    energy={best['energy_kwh']:.6f} kWh")
    print(f"    time={best['train_time_sec']:.2f} s")

    # All runs sorted by accuracy
    print(f"  All runs (sorted by acc):")
    for r in sorted(rs, key=lambda x: x["val_accuracy"], reverse=True)[:5]:
        phase = r["phase"]
        acc = r["val_accuracy"]
        energy = r["energy_kwh"]
        time = r["train_time_sec"]
        print(f"    phase={phase} acc={acc:.4f} energy={energy:.6f} time={time:.2f}")
