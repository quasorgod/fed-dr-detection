from common.config import _to_cfg, set_dotted
from orchestrator.fl_orchestrator import FLOrchestrator
from orchestrator.setup import Experiment


def _with(cfg, **kv):
    d = dict(cfg)
    import copy
    d = copy.deepcopy(d)
    for k, v in kv.items():
        set_dotted(d, k, v)
    return _to_cfg(d)


def test_tc_fr_5_1_end_to_end(cfg):
    s = FLOrchestrator(Experiment(_with(cfg, **{"train.rounds": 1}), "e2e")).run()
    assert s["rounds_completed"] == 1 and s["all_losses_finite"]
    assert s["uplink_bytes_per_node_per_round"] < s["fedavg_bytes_per_node_per_round"]


def test_tc_nfr_4_1_four_nodes_config_only(cfg):
    c = _with(cfg, **{"train.rounds": 1, "partition.num_nodes": 4,
                      "heterogeneity.profiles": ["clean", "blur_lowres", "color_shift", "clean"]})
    s4 = FLOrchestrator(Experiment(c, "four")).run()
    s3 = FLOrchestrator(Experiment(_with(cfg, **{"train.rounds": 1}), "three")).run()
    assert len(s4["heterogeneity"]) == 4
    assert s4["uplink_bytes_per_node_per_round"] == s3["uplink_bytes_per_node_per_round"]


def test_stops_before_exceeding_eps_max(cfg):
    s = FLOrchestrator(Experiment(_with(cfg, **{"train.rounds": 5, "dp.eps_max": 3.5}), "eps")).run()
    assert s["stop_reason"].startswith("eps_max")
    assert max(s["final_epsilon_per_node"].values()) <= 3.5


def test_digest_mode_keeps_local_model_and_runs(cfg):
    import torch
    c = _with(cfg, **{"train.rounds": 2, "train.local_init": "digest"})
    orch = FLOrchestrator(Experiment(c, "digest"))
    node = orch.nodes[0]
    s = orch.run()
    assert s["rounds_completed"] == 2 and s["all_losses_finite"]
    assert node.last_digest_loss is not None                       # digest ran in round 2
    g = orch.server.model.state_dict()
    assert any(not torch.equal(v, g[k]) for k, v in node.model.state_dict().items()
               if v.is_floating_point())                           # local != global (kept)


def test_trainable_only_limits_private_dp_runs(cfg):
    from common.model import build_model
    dp_model = build_model(_with(cfg, **{"model.trainable": "head"}))
    nodp_model = build_model(_with(cfg, **{"model.trainable": "head", "dp.enabled": False}))
    assert not all(p.requires_grad for p in dp_model.parameters())
    assert all(p.requires_grad for p in nodp_model.parameters())


def test_val_table_and_centralized_val_metrics(cfg):
    from eval.report import val_table
    from orchestrator.baselines import run_centralized
    exp = Experiment(_with(cfg, **{"baselines.centralized_epochs": 1}), "c")
    s = run_centralized(exp)
    assert s["val_metrics"] is not None
    assert "| c |" in val_table([exp.run_dir])


def test_posthoc_logit_adjust_tuned_on_val(cfg):
    s = FLOrchestrator(Experiment(_with(cfg, **{"train.rounds": 1, "eval.posthoc": True}), "ph")).run()
    ph = s["posthoc"]
    assert ph is not None and ph["tau"] in (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0)
    assert set(ph) >= {"val", "test", "prior"} and ph["test"]["n"] == s["metrics"]["global"]["n"]


def test_logit_adjust_boosts_rare_class():
    import numpy as np
    import torch
    from eval.metrics import compute_metrics
    prior = torch.tensor([0.7, 0.05, 0.15, 0.05, 0.05])
    z = torch.zeros(10, 5); z[:, 0] = 1.0; z[:5, 1] = 0.5          # rare class slightly under majority
    y = np.array([1] * 5 + [0] * 5)
    raw = compute_metrics(y, z.argmax(1).numpy())
    adj = compute_metrics(y, (z - 1.0 * torch.log(prior)).argmax(1).numpy())
    assert adj["per_class"]["Mild"]["recall"] > raw["per_class"]["Mild"]["recall"]


def test_select_best_round_on_val(cfg):
    import torch
    o = FLOrchestrator(Experiment(_with(cfg, **{"train.rounds": 3, "train.select_best": "qwk"}), "sel"))
    s = o.run()
    assert 1 <= s["selected_round"] <= 3 and s["selected_by"] == "qwk"
    import os
    final = torch.load(os.path.join(o.exp.ckpt_dir, "global_final.pt"))
    assert all(torch.equal(v, final[k]) for k, v in o.server.model.state_dict().items())
