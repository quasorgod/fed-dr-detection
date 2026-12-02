from eval.gia import attack_control, ssim
import torch


def test_ssim_identity_and_noise():
    a = torch.rand(3, 32, 32)
    assert ssim(a, a) > 0.999 and ssim(a, torch.rand(3, 32, 32)) < 0.2


def test_tc_nfr_1_1_attack_works_and_dp_blocks_it():
    r = attack_control(iters=300, sigma=1.5)
    assert r["raw_gradient"] > 0.6          # attack is real: reconstructs from raw gradients
    assert r["dp_sigma_1.5"] < 0.30         # DP-SGD release defeats it
