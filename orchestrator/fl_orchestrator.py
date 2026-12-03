"""FR5 — End-to-end federated orchestration (FedKD + FedLC + adaptive DP).

Each round t:
  server broadcast -> each node: load global, E local epochs DP-SGD at σ(t),
  logits on public batch -> server: FedKD avg -> FedLC -> KD distillation
  -> evaluate -> log -> checkpoint.
Stops after T rounds, on convergence (optional), or *before* a round that would
push any node past ε_max.
"""
from __future__ import annotations

import os
import time

import numpy as np
import torch

from common.model import count_params
from common.utils import save_json
from eval.metrics import evaluate
from eval.plots import plot_confusion, plot_rounds
from nodes.privacy import AdaptivePrivacyConfig
from orchestrator.setup import Experiment, RoundLogger, peak_vram_gb
from server.fedkd import FedKDServer


class FLOrchestrator:
    def __init__(self, exp: Experiment):
        self.exp, self.cfg = exp, exp.cfg
        self.nodes = exp.make_nodes()
        for n in self.nodes:
            n.attach_public(exp.public_ds)
        self.server = FedKDServer(self.cfg, exp.public_ds, exp.device)
        self.pcfg = AdaptivePrivacyConfig.from_cfg(self.cfg.dp)
        self.public_loader = exp.public_loader()
        self.test_loaders = exp.test_loaders()
        self.monitor_loaders, self.monitor_split = exp.monitor_loaders()
        self.logger = RoundLogger(os.path.join(exp.run_dir, "rounds.csv"))
        # what a FedAvg node would upload: its full model
        self.fedavg_bytes = self.nodes[0].weight_update().payload_bytes()

    def run(self) -> dict:
        cfg, exp = self.cfg, self.exp
        dp = cfg.dp.enabled
        T = cfg.train.rounds
        stop_reason, best, since_best = "completed_T_rounds", -1.0, 0
        best_sel = None  # (score, round, state_dict) of the best round on VAL
        print(f"[FL] {len(self.nodes)} nodes | {count_params(self.server.model) / 1e6:.2f}M params "
              f"| DP={dp} | FedLC={cfg.fedlc.enabled} | T={T}", flush=True)
        t_start = time.time()
        for t in range(T):
            sigma = self.pcfg.sigma(t) if dp else None
            if dp:
                proj = max(n.projected_epsilon(sigma) for n in self.nodes)
                if proj > self.pcfg.eps_max:
                    stop_reason = f"eps_max_reached_before_round_{t + 1}(projected {proj:.2f})"
                    print(f"[FL] stopping: {stop_reason}", flush=True)
                    break
            t0 = time.time()
            eps_now = max((n.epsilon() for n in self.nodes), default=0.0) if dp else 0.0
            msg = self.server.broadcast(eps_now)
            updates, node_stats = [], {}
            for node in self.nodes:
                node.receive_global(msg)
                node_stats[node.node_id] = node.local_train(sigma)
                updates.append(node.compute_logits(self.public_loader))
            distill_loss = self.server.step(updates)
            mon = evaluate(self.server.model, self.monitor_loaders, exp.device,
                           cfg.data.num_classes)
            g = mon["global"]
            uplink = max(u.payload_bytes() for u in updates)
            row = {
                "round": t + 1, "split": self.monitor_split, "sigma": sigma if dp else 0.0,
                "eps_max_node": max(s["epsilon"] for s in node_stats.values()) if dp else None,
                **{f"eps_{k}": s["epsilon"] for k, s in node_stats.items() if dp},
                **{f"loss_{k}": s["loss"] for k, s in node_stats.items()},
                **({f"digest_{n.node_id}": n.last_digest_loss for n in self.nodes}
                   if cfg.train.get("local_init", "global") == "digest" else {}),
                "all_losses_finite": all(s["finite"] for s in node_stats.values()),
                "distill_loss": distill_loss,
                "acc": g["accuracy"], "macro_f1": g["macro_f1"], "qwk": g["qwk"],
                "referable_acc": g["referable_accuracy"],
                "recall_mild": g["per_class"]["Mild"]["recall"],
                "recall_severe": g["per_class"]["Severe"]["recall"],
                "uplink_bytes_per_node": uplink, "fedavg_bytes_per_node": self.fedavg_bytes,
                "comm_reduction_pct": 100 * (1 - uplink / self.fedavg_bytes),
                "round_seconds": time.time() - t0,
                "peak_vram_gb": peak_vram_gb(exp.device),
            }
            self.logger.log(row)
            sel = cfg.train.get("select_best")
            if sel and self.monitor_split == "val":
                score = (g[sel], g["macro_f1"])
                if best_sel is None or score > best_sel[0]:
                    best_sel = (score, t + 1, {k: v.detach().clone() for k, v in
                                               self.server.model.state_dict().items()})
            if cfg.output.save_every_round:
                torch.save(self.server.model.state_dict(),
                           os.path.join(exp.ckpt_dir, f"round_{t + 1}.pt"))
            if cfg.train.convergence_patience:
                if g["macro_f1"] > best + 1e-4:
                    best, since_best = g["macro_f1"], 0
                else:
                    since_best += 1
                    if since_best >= cfg.train.convergence_patience:
                        stop_reason = f"converged_round_{t + 1}"
                        break

        torch.save(self.server.model.state_dict(), os.path.join(exp.ckpt_dir, "global_last.pt"))
        selected_round = len(self.logger.rows)
        if best_sel is not None:  # model selection on val; test is still evaluated once
            self.server.model.load_state_dict(best_sel[2])
            selected_round = best_sel[1]
        torch.save(self.server.model.state_dict(), os.path.join(exp.ckpt_dir, "global_final.pt"))
        metrics = evaluate(self.server.model, self.test_loaders, exp.device, cfg.data.num_classes)
        val_metrics = evaluate(self.server.model, self.monitor_loaders, exp.device,
                               cfg.data.num_classes) if self.monitor_split == "val" else None
        posthoc = None
        if cfg.get("eval", {}).get("posthoc", False) and self.monitor_split == "val":
            from eval.metrics import posthoc_logit_adjust
            prior = np.sum([n.class_counts for n in self.nodes], axis=0)
            posthoc = posthoc_logit_adjust(self.server.model, self.monitor_loaders,
                                           self.test_loaders, exp.device, prior)
        summary = {
            "mode": "fedkd" + ("+fedlc" if cfg.fedlc.enabled else "") + ("+dp" if dp else ""),
            "stop_reason": stop_reason,
            "rounds_completed": len(self.logger.rows),
            "selected_round": selected_round,
            "selected_by": cfg.train.get("select_best") if best_sel is not None else "last_round",
            "final_epsilon_per_node": {n.node_id: n.epsilon() for n in self.nodes} if dp else None,
            "delta": cfg.dp.delta if dp else None,
            "uplink_bytes_per_node_per_round": self.logger.rows[-1]["uplink_bytes_per_node"]
            if self.logger.rows else None,
            "fedavg_bytes_per_node_per_round": self.fedavg_bytes,
            "all_losses_finite": all(r["all_losses_finite"] for r in self.logger.rows),
            "total_train_seconds": time.time() - t_start,
            "setup_seconds": exp.setup_seconds,
            "peak_vram_gb": peak_vram_gb(exp.device),
            "heterogeneity": exp.het_metrics,
            "dedup": exp.dedup_stats,
            "public_batch_size": len(exp.public_ds),
            "public_overlap_removed": exp.public_overlap_removed,
            "metrics": metrics,          # TEST split, evaluated once
            "val_metrics": val_metrics,
            "posthoc": posthoc,
        }
        save_json(summary, os.path.join(exp.run_dir, "final_metrics.json"))
        plot_rounds(self.logger.rows, os.path.join(exp.run_dir, "curves.png"))
        plot_confusion(metrics["global"]["confusion_matrix"],
                       os.path.join(exp.run_dir, "confusion_matrix.png"), summary["mode"])
        return summary
