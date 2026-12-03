"""Build app/data/federation.json (what the Federation and Privacy pages show) from run folders.

    python -m app.build_dashboard --main results/best_s42 \
        --seeds results/best_s42 results/best_s1 results/best_s2 \
        --nodp results/best_nodp_s42 --baselines extra_baselines.json --gia results/gia

--baselines: optional JSON list of {"name","mode","accuracy","macro_f1","qwk","referable_accuracy"}
for runs that are not in a results folder (e.g. the centralized / FedAvg reference runs).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import time

import numpy as np

ROUND_KEYS = ["round", "sigma", "eps_max_node", "acc", "macro_f1", "qwk", "referable_acc",
              "recall_mild", "recall_severe"]
TEST_KEYS = ["accuracy", "macro_f1", "qwk", "referable_accuracy"]


def _f(v):
    try:
        return round(float(v), 4)
    except (TypeError, ValueError):
        return None


def load_run(d: str) -> dict:
    with open(os.path.join(d, "final_metrics.json")) as f:
        fm = json.load(f)
    rounds = []
    p = os.path.join(d, "rounds.csv")
    if os.path.exists(p):
        with open(p) as f:
            rounds = [{k: _f(r.get(k)) for k in ROUND_KEYS} for r in csv.DictReader(f)]
    g = fm["metrics"]["global"]
    return {
        "name": os.path.basename(d.rstrip("/")),
        "mode": fm.get("mode"),
        "selected_round": fm.get("selected_round"),
        "rounds_completed": fm.get("rounds_completed"),
        "epsilon": fm.get("final_epsilon_per_node"),
        "delta": fm.get("delta"),
        "uplink_bytes": fm.get("uplink_bytes_per_node_per_round"),
        "fedavg_bytes": fm.get("fedavg_bytes_per_node_per_round"),
        "public_images": fm.get("public_batch_size"),
        "train_seconds": round(fm.get("total_train_seconds") or 0),
        "nodes": {k: {"total": v["total"], "class_counts": v["class_counts"],
                      "kl": round(v["kl_vs_global"], 3)} for k, v in fm.get("heterogeneity", {}).items()},
        "node_test": {k: {"accuracy": _f(fm["metrics"][k]["accuracy"]), "qwk": _f(fm["metrics"][k]["qwk"]),
                          "n": fm["metrics"][k]["n"]} for k in fm["metrics"] if k != "global"},
        "test": {**{k: _f(g[k]) for k in TEST_KEYS},
                 "per_class": {c: {m: _f(v[m]) for m in ("precision", "recall", "f1")} | {"support": v["support"]}
                               for c, v in g["per_class"].items()},
                 "confusion_matrix": g["confusion_matrix"]},
        "rounds": rounds,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", required=True)
    ap.add_argument("--seeds", nargs="*", default=[])
    ap.add_argument("--nodp")
    ap.add_argument("--baselines")
    ap.add_argument("--gia")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "data", "federation.json"))
    a = ap.parse_args()

    main_run = load_run(a.main)
    seeds = [load_run(d) for d in a.seeds]
    out = {"generated": time.strftime("%Y-%m-%d"), "main": main_run}
    if seeds:
        out["seeds"] = {"n": len(seeds), "names": [s["name"] for s in seeds],
                        **{k: [round(float(np.mean([s["test"][k] for s in seeds])), 4),
                               round(float(np.std([s["test"][k] for s in seeds])), 4)] for k in TEST_KEYS}}
    comp = [{"name": "FedKD + DP (ours)", "mode": main_run["mode"], **{k: main_run["test"][k] for k in TEST_KEYS},
             "epsilon": max((main_run["epsilon"] or {"": None}).values())}]
    if a.nodp:
        nd = load_run(a.nodp)
        comp.append({"name": "FedKD, no DP", "mode": nd["mode"], **{k: nd["test"][k] for k in TEST_KEYS},
                     "epsilon": None, "recall": {c: v["recall"] for c, v in nd["test"]["per_class"].items()}})
    if a.baselines:
        with open(a.baselines) as f:
            comp += json.load(f)
    out["comparison"] = comp
    if a.gia:
        with open(os.path.join(a.gia, "gia_results.json")) as f:
            out["gia"] = json.load(f)
        for name in os.listdir(a.gia):
            if name.endswith(".png"):
                shutil.copy(os.path.join(a.gia, name), os.path.join(os.path.dirname(a.out), name))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
