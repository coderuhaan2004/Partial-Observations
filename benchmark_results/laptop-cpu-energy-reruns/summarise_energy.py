"""Summarise repeated CPU energy runs: per-run table and mean/std per model."""
import glob
import json
import sys

import numpy as np

directory = sys.argv[1]
rows = {}
print(f"{'run':<6}{'model':<20}{'runtime':<12}{'idle W':>8}{'busy W':>8}{'total mJ':>10}{'dyn mJ':>9}{'ms/call':>9}")
for path in sorted(glob.glob(directory + "/run*.json")):
    report = json.load(open(path))
    for r in report["results"]:
        p = r["power"]
        key = (r["model"], r["runtime"])
        rows.setdefault(key, []).append(
            (p["idle_w"], p["busy_w"], p["energy_per_sample_mj"], p["dynamic_energy_per_sample_mj"], r["median_ms"])
        )
        print(f"{report['label']:<6}{r['model']:<20}{r['runtime']:<12}{p['idle_w']:8.2f}{p['busy_w']:8.2f}"
              f"{p['energy_per_sample_mj']:10.2f}{p['dynamic_energy_per_sample_mj']:9.2f}{r['median_ms']:9.1f}")
print("\nmean ± std over runs (sample std)")
for (model, runtime), values in sorted(rows.items()):
    a = np.array(values)
    m, s = a.mean(0), a.std(0, ddof=1) if len(a) > 1 else np.zeros(a.shape[1])
    print(f"{model:<20}{runtime:<12} n={len(a)}  idle {m[0]:.2f}±{s[0]:.2f} W  busy {m[1]:.2f}±{s[1]:.2f} W  "
          f"total {m[2]:.2f}±{s[2]:.2f} mJ  dynamic {m[3]:.2f}±{s[3]:.2f} mJ  call {m[4]:.1f}±{s[4]:.1f} ms")
