import os
import json

print("baseline_results.json exists:", os.path.exists('outputs/baseline_results.json'))
print("mlruns exists:", os.path.isdir('mlruns/464206126314242750'))

if os.path.exists('outputs/baseline_results.json'):
    with open('outputs/baseline_results.json') as f:
        d = json.load(f)
    print("Datasets in baseline:", list(d.keys()))

# Test statistics module
from analysis.statistics import analyze_baselines
a = analyze_baselines()
print("Analysis datasets:", list(a.keys()))
if a:
    first_ds = list(a.keys())[0]
    print(f"{first_ds} analysis:", list(a[first_ds].keys()))
