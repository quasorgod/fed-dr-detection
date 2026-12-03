"""Mean ± std over seed runs:  python scripts/seed_summary.py best_s42 best_s1 best_s2"""
import json
import sys

import numpy as np

runs = sys.argv[1:]
R = {r: json.load(open(f"results/{r}/final_metrics.json")) for r in runs}
G = {r: R[r]["metrics"]["global"] for r in runs}
for m in ("accuracy", "macro_f1", "qwk", "referable_accuracy"):
    v = [G[r][m] for r in runs]
    print(f"SEEDS {m:20s} {np.mean(v):.3f} +- {np.std(v):.3f}   per-seed {[round(x, 3) for x in v]}")
print("SEEDS eps", [round(max((R[r].get("final_epsilon_per_node") or {"-": 0}).values()), 2) for r in runs],
      "| selected rounds", [R[r].get("selected_round") for r in runs])
print("SEEDS mild/severe recall", {r: (round(G[r]["per_class"]["Mild"]["recall"], 2),
                                       round(G[r]["per_class"]["Severe"]["recall"], 2)) for r in runs})
V = {r: R[r].get("val_metrics") or {} for r in runs}
if all("global" in V[r] for r in runs):
    for m in ("accuracy", "macro_f1", "qwk"):
        v = [V[r]["global"][m] for r in runs]
        print(f"SEEDS VAL {m:16s} {np.mean(v):.3f} +- {np.std(v):.3f}")
    print("SEEDS VAL severe recall", [round(V[r]["global"]["per_class"]["Severe"]["recall"], 2) for r in runs])
