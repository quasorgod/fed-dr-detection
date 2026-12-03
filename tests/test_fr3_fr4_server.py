import timm
import torch
import torch.nn.functional as F

from common.model import bn_to_gn
from orchestrator.messages import LogitUpdate, WeightUpdate
from server.fedkd import FedKDLoss, fedkd_aggregate, fedlc_calibrate


def test_tc_fr_3_1_weighted_logit_average():
    z1, z2 = torch.ones(4, 5), torch.zeros(4, 5)
    u = [LogitUpdate("a", z1, 300), LogitUpdate("b", z2, 100)]
    assert torch.allclose(fedkd_aggregate(u), torch.full((4, 5), 0.75))
    assert set(vars(u[0])) == {"node_id", "logits", "sample_count", "class_counts"}  # no weights


def test_tc_fr_3_2_payload_and_reduction():
    upd = LogitUpdate("node_1", torch.randn(1000, 5), 1330)
    model = bn_to_gn(timm.create_model("mobilevit_s", pretrained=False, num_classes=5))
    fedavg = WeightUpdate("node_1", model.state_dict(), 1330)
    assert upd.payload_bytes() <= 20 * 1024
    assert 1 - upd.payload_bytes() / fedavg.payload_bytes() >= 0.95
    # 5-class head: 4.94M params = 19.8 MB (report's 5.6M / ~22 MB counts the 1000-class ImageNet head)
    assert fedavg.payload_bytes() > 15 * 1024 * 1024


def test_tc_fr_4_1_fedlc_boosts_minority():
    z = torch.zeros(100, 5)
    z[:, 0] = 2.0                                  # No-DR dominated teacher
    prior = F.softmax(z, 1).mean(0)
    cal = fedlc_calibrate(z, prior, tau=1.0)
    assert F.softmax(cal, 1)[:, 1].mean() > F.softmax(z, 1)[:, 1].mean()
    assert torch.allclose(fedlc_calibrate(z, prior, tau=0.0), z)


def test_kd_loss_zero_when_matched():
    z = torch.randn(8, 5)
    assert FedKDLoss(3.0)(z, z).abs() < 1e-6
    assert FedKDLoss(3.0)(z, -z) > 0


def test_class_aware_probability_aggregation_no_veto():
    # node A saw Mild (class 1), node B never did and gives it a huge negative logit
    zA = torch.tensor([[0.0, 3.0, 0.0, 0.0, 0.0]])
    zB = torch.tensor([[0.0, -30.0, 0.0, 0.0, 0.0]])
    uA = LogitUpdate("A", zA, 100, [50, 50, 0, 0, 0])
    uB = LogitUpdate("B", zB, 300, [300, 0, 0, 0, 0])
    assert fedkd_aggregate([uA, uB]).argmax(1).item() != 1            # report formula: vetoed
    z = fedkd_aggregate([uA, uB], space="probs", weighting="class_counts")
    assert z.argmax(1).item() == 1                                     # Mild survives
    assert torch.allclose(fedkd_aggregate([uA, uB], "logits", "samples"),
                          0.25 * zA + 0.75 * zB)                       # default unchanged


def test_balance_weights_upweight_rare_class():
    from server.fedkd import balance_weights
    z = torch.tensor([[5.0, 0, 0], [0, 0, 5.0]])
    w = balance_weights(z, torch.tensor([0.8, 0.15, 0.05]), 1.0)
    assert w[1] > w[0] and abs(w.mean().item() - 1) < 1e-5
    assert FedKDLoss(3.0)(z, z, w).abs() < 1e-6
