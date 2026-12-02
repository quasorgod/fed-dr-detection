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
