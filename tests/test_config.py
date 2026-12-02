import os

from common.config import load_config

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_cli_overrides_types():
    c = load_config(os.path.join(ROOT, "configs", "default.yaml"),
                    ["fedkd.distill_lr=3e-4", "train.rounds=3", "dp.enabled=false",
                     "model.norm=frozen_bn", "dp.sigma_min=null", "heterogeneity.profiles=[a,b]"])
    assert c.fedkd.distill_lr == 3e-4 and isinstance(c.fedkd.distill_lr, float)
    assert c.train.rounds == 3 and c.dp.enabled is False and c.model.norm == "frozen_bn"
    assert c.dp.sigma_min is None and c.heterogeneity.profiles == ["a", "b"]
    for k in ("lr", "weight_decay"):
        assert isinstance(c.train[k], float)
