"""Entry point.

  python main.py partition   --config configs/default.yaml        # FR1 only
  python main.py pretrain    --config configs/default.yaml        # public EyePACS pretraining
  python main.py fl          --config configs/default.yaml        # FR2-FR5 (main system)
  python main.py fl          --config configs/default.yaml --set fedlc.enabled=false --name fedkd_nolc
  python main.py fedavg      --config configs/default.yaml        # FR6 baseline
  python main.py centralized --config configs/default.yaml        # FR6 baseline
  python main.py gia         --config configs/default.yaml --checkpoint checkpoints/<run>/global_final.pt
  python main.py report      --runs results/*                     # test-case table
"""
from __future__ import annotations

import argparse
import glob
import json

from common.config import load_config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["partition", "pretrain", "fl", "fedavg", "centralized", "gia",
                                    "report"])
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--set", nargs="*", default=[], help="dotted overrides, e.g. train.rounds=5")
    ap.add_argument("--name", default=None, help="run name (results/<name>)")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--runs", nargs="*", default=None)
    ap.add_argument("--val", action="store_true", help="report: compact table on the val split")
    a = ap.parse_args()

    if a.cmd == "report":
        from eval.report import build_report, val_table
        runs = a.runs or sorted(glob.glob("results/*"))
        print(val_table(runs) if a.val else build_report(runs, "results/test_case_report.md"))
        return

    cfg = load_config(a.config, a.set)
    from orchestrator.setup import Experiment

    default_names = {"fl": cfg.run_name, "fedavg": "fedavg", "centralized": "centralized",
                     "gia": "gia", "partition": "partition",
                     "pretrain": "pretrain"}
    exp = Experiment(cfg, a.name or default_names[a.cmd])

    if a.cmd == "partition":
        out = exp.het_metrics
    elif a.cmd == "pretrain":
        from orchestrator.pretrain import run_pretrain
        s = run_pretrain(exp)
        out = {"checkpoint": s["checkpoint"],
               "eyepacs_holdout_acc": s["eyepacs_holdout"]["accuracy"],
               "eyepacs_holdout_qwk": s["eyepacs_holdout"]["qwk"]}
    elif a.cmd == "fl":
        from orchestrator.fl_orchestrator import FLOrchestrator
        out = FLOrchestrator(exp).run()
        out = {k: v for k, v in out.items() if k not in ("metrics", "heterogeneity")} | {
            "global": {k: out["metrics"]["global"][k] for k in
                       ("accuracy", "macro_f1", "qwk", "referable_accuracy", "zero_recall_classes")}}
    elif a.cmd == "fedavg":
        from orchestrator.baselines import run_fedavg
        out = run_fedavg(exp)["metrics"]["global"]
    elif a.cmd == "centralized":
        from orchestrator.baselines import run_centralized
        out = run_centralized(exp)["metrics"]["global"]
    elif a.cmd == "gia":
        from eval.gia import run_gia
        out = run_gia(exp, a.checkpoint)
        out = {k: (v.get("mean_ssim", v) if isinstance(v, dict) else v) for k, v in out.items()}
    print(json.dumps(out, indent=2, default=str))


if __name__ == "__main__":
    main()
