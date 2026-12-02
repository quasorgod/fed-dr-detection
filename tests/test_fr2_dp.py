import math

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from opacus.accountants import RDPAccountant

from common.model import build_model
from nodes.privacy import AdaptivePrivacyConfig, GradientPrivacyManager


def _cfg_with(cfg, **kv):
    from common.config import _to_cfg, set_dotted
    import copy
    d = copy.deepcopy(dict(cfg))
    for k, v in kv.items():
        set_dotted(d, k, v)
    return _to_cfg(d)


def tiny_net():
    return nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.GroupNorm(4, 8), nn.SiLU(),
                         nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(8, 5))


def test_sigma_schedule_matches_report():
    p = AdaptivePrivacyConfig()  # report defaults
    assert p.sigma(0) == pytest.approx(1.5)
    assert p.sigma(19) == pytest.approx(1.5 * math.exp(-0.07 * 19))
    assert all(p.sigma(t) > p.sigma(t + 1) for t in range(19))
    assert AdaptivePrivacyConfig(sigma_min=1.0).sigma(19) == 1.0


@pytest.mark.parametrize("kind", ["tiny", "mobilevit"])
def test_per_sample_grads_exact(cfg, kind):
    torch.manual_seed(0)
    model = tiny_net() if kind == "tiny" else build_model(_cfg_with(cfg, **{"model.trainable": "all"}))
    model.eval()
    x, y = torch.randn(3, 3, 64, 64), torch.tensor([0, 2, 4])
    psg, losses = GradientPrivacyManager(model, AdaptivePrivacyConfig()).per_sample_grads(x, y)
    for i in range(3):
        model.zero_grad()
        F.cross_entropy(model(x[i:i + 1]), y[i:i + 1]).backward()
        for k, p in model.named_parameters():
            if p.requires_grad:
                assert torch.allclose(psg[k][i], p.grad, atol=1e-5), k


def test_clipping_bounds_update():
    torch.manual_seed(0)
    model = tiny_net()
    gpm = GradientPrivacyManager(model, AdaptivePrivacyConfig(max_grad_norm=0.5))
    x, y = torch.randn(8, 3, 16, 16) * 50, torch.randint(0, 5, (8,))
    psg, _ = gpm.per_sample_grads(x, y)
    gpm.privatize(psg, sigma=0.0, expected_batch=8)
    total = math.sqrt(sum(float((p.grad ** 2).sum()) for p in model.parameters()))
    assert total <= 0.5 + 1e-5  # mean of vectors each with norm <= C


def test_tc_fr_2_2_accountant_matches_opacus():
    model = tiny_net()
    gpm = GradientPrivacyManager(model, AdaptivePrivacyConfig())
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    ref = RDPAccountant()
    pc = AdaptivePrivacyConfig()
    for t in range(3):
        for _ in range(5):
            gpm.dp_step(torch.randn(4, 3, 16, 16), torch.randint(0, 5, (4,)), opt,
                        pc.sigma(t), 0.05, 4.0)
            ref.step(noise_multiplier=pc.sigma(t), sample_rate=0.05)
    assert gpm.epsilon() == pytest.approx(ref.get_epsilon(1e-5))
    assert gpm.projected_epsilon(1.0, 0.05, 10) > gpm.epsilon()


def test_empty_poisson_batch_still_noises_and_accounts():
    model = tiny_net()
    gpm = GradientPrivacyManager(model, AdaptivePrivacyConfig())
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    g, loss = gpm.dp_step(torch.empty(0, 3, 16, 16), torch.empty(0, dtype=torch.long), opt, 1.0, .1, 2.)
    assert loss is None and len(gpm.accountant.history) == 1


def _node(cfg, labels):
    from common.data import _synthetic_bank
    from common.utils import get_device
    from nodes.hospital_node import HospitalNode
    b = _synthetic_bank(len(labels), cfg.data.img_size, 0)
    return HospitalNode("n", b.images, labels, b.images[:8], labels[:8], cfg, get_device("cpu"))


def test_tc_fr_2_1_node_trains_and_emits_logits(cfg):
    from torch.utils.data import DataLoader
    from common.data import ArrayDataset, build_transforms
    labels = np.random.default_rng(0).integers(0, 5, 40)
    node = _node(cfg, labels)
    stats = node.local_train(sigma=1.5)
    assert stats["finite"] and stats["epsilon"] > 0
    pub = DataLoader(ArrayDataset(np.zeros((10, 64, 64, 3), np.uint8), None, build_transforms(False)),
                     batch_size=4)
    upd = node.compute_logits(pub)
    assert upd.logits.shape == (10, 5) and upd.sample_count == 40


def test_tc_nfr_5_1_missing_class_no_nan(cfg):
    labels = np.random.default_rng(0).choice([0, 2, 3, 4], 40)   # no Mild, like Node 2
    node = _node(cfg, labels)
    for t in range(2):
        assert node.local_train(sigma=AdaptivePrivacyConfig().sigma(t))["finite"]
    assert all(torch.isfinite(p).all() for p in node.model.parameters())


def test_partial_trainable_dp_only_updates_unfrozen(cfg):
    from common.config import _to_cfg, set_dotted
    import copy
    d = copy.deepcopy(dict(cfg))
    set_dotted(d, "model.trainable", "final")
    model = build_model(_to_cfg(d))
    before = {k: v.clone() for k, v in model.state_dict().items()}
    gpm = GradientPrivacyManager(model, AdaptivePrivacyConfig())
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    gpm.dp_step(torch.randn(4, 3, 64, 64), torch.randint(0, 5, (4,)), opt, 1.0, 0.1, 4.0)
    after = model.state_dict()
    changed = {k for k in before if not torch.equal(before[k], after[k])}
    assert changed and all(k.startswith(("final_conv.", "head.")) for k in changed)


def _frozen_bn_cfg(cfg):
    return _cfg_with(cfg, **{"model.norm": "frozen_bn", "model.trainable": "all"})


def test_frozen_bn_per_sample_grads_exact_and_stats_fixed(cfg):
    from common.model import train_mode
    torch.manual_seed(0)
    model = train_mode(build_model(_frozen_bn_cfg(cfg)))
    bn = [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    assert bn and not any(m.training for m in bn)
    stats = {k: v.clone() for k, v in model.state_dict().items() if "running" in k}
    x, y = torch.randn(3, 3, 64, 64), torch.tensor([0, 2, 4])
    psg, _ = GradientPrivacyManager(model, AdaptivePrivacyConfig()).per_sample_grads(x, y)
    for i in range(3):
        model.zero_grad()
        F.cross_entropy(model(x[i:i + 1]), y[i:i + 1]).backward()
        for k, p in model.named_parameters():
            if p.requires_grad:
                assert torch.allclose(psg[k][i], p.grad, atol=1e-5), k
    model(x)  # forward in "train" mode must not touch running stats
    assert all(torch.equal(v, model.state_dict()[k]) for k, v in stats.items())


def test_all_trainable_context_restores_flags(cfg):
    from common.config import _to_cfg, set_dotted
    from common.model import all_trainable
    import copy
    d = copy.deepcopy(dict(cfg))
    set_dotted(d, "model.trainable", "head")
    m = build_model(_to_cfg(d))
    before = [p.requires_grad for p in m.parameters()]
    with all_trainable(m):
        assert all(p.requires_grad for p in m.parameters())
    assert [p.requires_grad for p in m.parameters()] == before and not all(before)
