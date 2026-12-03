# Changes vs the Phase-2 report

`configs/report_original.yaml` reproduces the report's design exactly.
`configs/default.yaml` is the improved design; each change below is marked `[CHANGED]` there.
Numbers are from 2–8 round diagnostic runs on Kaggle (2× T4), seed 42. Final numbers will
replace them once the full runs finish.

## Evaluation integrity

| # | Change | Why |
|---|---|---|
| E1 | **Near-duplicate removal** (256-bit dHash, ≤10 bits apart). Groups with one label keep one image; groups with conflicting labels are dropped. Public images that duplicate a labelled image are removed. | APTOS contains the same photo under different IDs. Without this, copies can land in both train and test (leakage), and conflicting copies are label noise. |
| E2 | **Train / val / test = 70 / 10 / 20 per hospital** (stratified). All per-round monitoring and tuning uses val; test is evaluated once, at the end. | Tuning on test inflates results. |

## Model

| # | Change | Evidence |
|---|---|---|
| M1 | **Frozen pretrained BatchNorm** instead of GroupNorm. BN always runs in eval mode with ImageNet statistics, which is per-sample and therefore DP-safe (the DP engine enforces this). | Centralized, 8 epochs, same everything else: GroupNorm 72.0% acc / QWK 0.70 → frozen BN **83.8% / QWK 0.89 / macro-F1 0.71**. |
| M2 | **Per-sample gradients with `torch.func.vmap`** over the whole model; Opacus is kept for Poisson sampling and RDP accounting. | Opacus' per-layer hooks give wrong per-sample gradients for MobileViT, because its transformer folds patches into the batch dimension. Exactness is verified against autograd in the tests. |

## Differential privacy (FR2 / NFR1)

| # | Change | Evidence |
|---|---|---|
| P1 | **σ(t) = 2.0·e^(−0.07t), floored at 1.5** (report: σ₀ = 1.5, no floor) | Report schedule decays to σ ≈ 0.40, giving **ε ≈ 27–35** after T = 20 (Opacus RDP accountant), so NFR1 (ε ≤ 10) is impossible. New schedule: worst-node ε ≈ 8.2. Still adaptive (decaying). |
| P2 | **Expected DP batch 64** (report: 16) | At B = 16 on the full model the injected noise has norm ≈ 208 against a clipped signal ≤ 1. Benchmark at report settings: accuracy ≈ chance. |
| P3 | **DP-SGD updates only the final conv + classifier** (~107K params) on private data. Steps on **public** data (server distillation, node digest) update the whole network. | Noise norm scales with √(#params): 208 → ~8. Public-data steps cost no privacy budget. |

## Federated aggregation (FR3 / FR4 / FR5)

| # | Change | Evidence |
|---|---|---|
| A1 | **FedLC prior from label counts** (5 integers per node per round), as in Zhang et al. 2022. Previous implementation estimated the prior from the teacher's own predictions. | Self-estimated prior forces the mean prediction to uniform and erases the class imbalance information. |
| A2 | **FedLC off in the main runs**, kept as an ablation (report: τ = 1.0) | Stacked on class-aware voting it double-corrects: val acc 0.764 → 0.715 without DP, 0.125 with DP. |
| A3 | **Ensemble in probability space, per-class votes weighted by each node's class count** (report: z̄ = Σ (n_k/n)·z_k on raw logits) | A node that never saw a class (Node 2 has 0 Mild) outputs a large negative logit for it and vetoes it under logit averaging. No-DP, 5 rounds: best macro-F1 0.38 → **0.52**, best QWK 0.73 → **0.80**. |
| A4 | ~~Digest mode~~: **reverted.** Implemented (nodes keep their own model and distil the global one on public data), but on val it was slightly worse than loading the global weights (0.755 vs 0.764 acc). | Sweep 1. |
| A5 | Server distillation: 5 epochs at lr 3e-4 (was 2 epochs at lr 1e-4; neither specified in the report). | Distillation loss was ~1e-4, meaning the server learned almost nothing per round. |

## Validation sweep 1 (6 rounds, val split, after dedup)

| Run | Val acc | Val QWK | Val referable |
|---|---|---|---|
| Centralized (ImageNet start, 10 epochs, full fine-tune) | 0.826 | 0.891 | 0.912 |
| FL no DP, global init, class-aware prob voting, no FedLC | **0.764** | **0.814** | 0.900 |
| FL no DP, digest init, class-aware voting | 0.755 | 0.798 | 0.895 |
| FL no DP, global init, sample-weighted + FedLC τ=0.5 | 0.715 | 0.782 | 0.903 |
| FL + DP (final / head / digest), ImageNet start, lr 3e-4 | 0.516 | 0.000 | 0.613 |
| FL + DP + FedLC τ=0.5 | 0.125 | 0.096 | 0.464 |

Findings:
- **Global init beats digest**, so A4 (digest) is reverted to `local_init: global`.
- **Class-aware probability voting already rebalances.** Adding FedLC on top over-corrects,
  so FedLC is off in the main runs and kept as an ablation.
- **Under DP every setting collapses to "always No-DR".** A local check shows the DP
  machinery is correct: with σ = 0 the DP path reaches 99% vs 100% for normal training on
  synthetic data. Training only the head on top of non-fundus (ImageNet) features fails even
  without noise, and lr 3e-4 is too small for noisy steps. This motivates:

## Public pretraining (new)

| # | Change | Why |
|---|---|---|
| D1 | **Pretrain MobileViT-S on EyePACS 2015** (35,126 labelled fundus photos, CC0 224-px Kaggle copy, different source/country from APTOS) before federated training; BatchNorm adapts here, then stays frozen. | Public data costs no privacy budget. The DP phase then only has to adjust a head that already recognises DR, which is the standard recipe for usable DP fine-tuning. |
| D2 | **Separate DP learning rate** (`dp.lr`, swept over 1e-3 to 1e-2) | Noisy DP-SGD steps need a larger step size than clean fine-tuning. |
| D3 | Copies that mix APTOS into EyePACS ("2015 & 2019" sets) are deliberately **not** used. | They would put APTOS images (possibly our test images) into pretraining. |

## Validation sweep 2 (6 rounds, val split)

| Run | Val acc | Val QWK | Val referable |
|---|---|---|---|
| Centralized, EyePACS start | 0.855 | 0.922 | 0.932 |
| **FL + DP, EyePACS start, head, dp.lr 1e-2** | **0.806** | **0.877** | 0.906 |
| FL + DP, EyePACS start, final conv + head, lr 3e-3 / 1e-3 | 0.789 / 0.792 | 0.851 / 0.843 | 0.906 / 0.895 |
| FL + DP, EyePACS start, last stage, lr 1e-3 | 0.792 | 0.823 | 0.897 |
| FL no DP, EyePACS start | 0.792 | 0.865 | 0.903 |
| FL + DP, ImageNet start, head, lr 1e-2 | 0.536 | 0.391 | 0.684 |

EyePACS pretraining (8 epochs, 33.4k train / 1.7k holdout): holdout acc 0.809, QWK 0.698.
Before seeing any APTOS data, it already reaches APTOS val acc 0.695, QWK 0.83.
**Pretraining is the single biggest gain under DP (val acc 0.54 → 0.81).**

## FINAL RESULTS (Kaggle version 4, 2× T4, 73 min, seed 42) — pooled held-out TEST split

Final config (= `configs/default.yaml`): EyePACS-pretrained MobileViT-S, frozen BN; DP-SGD on
the classifier head only, lr 1e-2, expected batch 64, C = 1, σ(t) = 2.0·e^(−0.07t) floored at
1.5, E = 1 local epoch, T = 20 rounds, δ = 1e-5; nodes reload the global model each round;
class-aware probability-space ensemble; FedLC off; public batch of 1,000 unlabeled APTOS test
images; server distillation 5 epochs at lr 3e-4.

| Model | Acc | Macro-F1 | QWK | Referable acc | ε | Uplink / node / round |
|---|---|---|---|---|---|---|
| Centralized, no privacy (ceiling) | 0.850 | 0.692 | 0.891 | 0.938 | ∞ | – |
| FedAvg, no privacy (shares weights) | 0.833 | 0.630 | 0.883 | 0.934 | ∞ | 18.9 MB |
| FedKD, no DP | 0.818 | 0.621 | 0.860 | 0.917 | ∞ | 18.0 KB |
| **FedKD + DP (ours)** | **0.793** | **0.455** | **0.857** | **0.904** | **8.95** | **18.0 KB** |
| Original report design (ImageNet, B = 16, σ₀ = 1.5, logit average + FedLC τ = 1) | 0.165 | 0.095 | −0.088 | 0.431 | 9.57 (stopped at round 11) | 19.5 KB |

- **Privacy:** ε = 8.95 after all 20 rounds (δ = 1e-5, worst node); NFR1 met.
- **Communication:** 99.90% less uplink than FedAvg.
- **Leakage check, EyePACS vs APTOS:** 0 of 3,662 APTOS images within 10 bits of any EyePACS
  image; the closest pair is 35 bits apart.
- **Gradient inversion (2 targets, 1000 iterations):** SSIM ≤ 0.015 in every scenario. The
  positive control (small CNN) reaches SSIM 0.933 on raw gradients vs 0.004 under DP, so the
  attack works and DP stops it. On MobileViT-S at 224 px the attack fails even on raw FedAvg
  gradients (0.011), so the MobileViT numbers alone don't prove DP's effect; the control is the
  evidence.
- **Cost of privacy:** −2.5 pts acc vs FedKD without DP, −5.7 vs centralized; QWK −0.03.
- **Known weakness:** under DP the model almost never predicts Mild or Severe (recall ≈ 0), so
  macro-F1 is low. These are the rarest classes and the noisy head learns the majority structure
  first. Next steps: class-balanced local loss or a mild FedLC (τ ≈ 0.25) on top of class-aware
  voting; multiple seeds.

## Seeds + rebalancing (Kaggle version 5, test split)

| Run | Acc | Macro-F1 | QWK | Referable acc | ε |
|---|---|---|---|---|---|
| Final config, seed 42 (re-run) | 0.765 | 0.410 | 0.797 | 0.897 | 8.95 |
| Final config, seed 1 | 0.615 | 0.340 | 0.720 | 0.895 | 8.95 |
| Final config, seed 2 | 0.778 | 0.432 | 0.823 | 0.915 | 5.63 |
| **Mean ± std (3 seeds)** | **0.719 ± 0.074** | 0.394 ± 0.039 | 0.780 ± 0.044 | **0.903 ± 0.009** | ≤ 8.95 |
| + FedLC τ = 0.25 (seed 42) | 0.764 | 0.449 | 0.837 | 0.907 | 8.95 |

Findings:
- **5-class accuracy is unstable across seeds** (0.62–0.78). Seed 42 re-run gave 0.765 vs
  0.793 in version 4, so GPU/sampling nondeterminism alone moves it by ~3 points. The
  last-round global model can land in a bad spot. Referable-DR accuracy is stable at ~0.90.
- **Post-hoc logit adjustment did not help** (mean macro-F1 0.394 → 0.395, accuracy down):
  τ chosen on val does not transfer to test, given the tiny val counts for Mild/Severe.
  It is kept in the code but should not be claimed as an improvement.
- **FedLC τ = 0.25 helps slightly** (macro-F1 +0.04, QWK +0.04 vs the same seed); needs
  confirmation over seeds.
- Next fix: keep the global model from the **best round on val** (standard model
  selection; test untouched) instead of the last round, which should remove the bad-snapshot
  variance. Then re-run 3 seeds.

## Final: best-val-round selection + FedLC τ = 0.25, 3 seeds (Kaggle v8)

The global model kept is the round with the best **val** QWK (the test set is evaluated
once, on that model). The pretrained EyePACS checkpoint was regenerated in the same run
(holdout acc 0.814, QWK 0.716).

| Run | Acc | Macro-F1 | QWK | Referable acc | ε | Selected round |
|---|---|---|---|---|---|---|
| seed 42 | 0.801 | 0.493 | 0.864 | 0.908 | 8.95 | 4 |
| seed 1 | 0.831 | 0.557 | 0.903 | 0.915 | 8.95 | 5 |
| seed 2 | 0.779 | 0.447 | 0.819 | 0.918 | 5.63 | 5 |
| **mean ± std** | **0.804 ± 0.021** | **0.499 ± 0.045** | **0.862 ± 0.034** | **0.914 ± 0.004** | ≤ 10 | |
| no-DP, seed 42 | 0.795 | 0.581 | 0.835 | 0.904 | ∞ | |

- Best-round selection fixed the instability: accuracy std 0.074 → 0.021, mean 0.719 → 0.804.
- The DP model matches the no-DP federated model on accuracy and referable accuracy; DP
  costs macro-F1 (rare classes).
- Remaining weakness: Mild recall 0.04–0.18 and Severe recall 0 under DP. Referable DR
  (grade ≥ 2) is still caught at 91%.

## Tried and rejected: class-balanced distillation (Kaggle v9)

The server's distillation loss weights each public image by Σ_c p(c)/prior_c^β, so rare grades
count more (`fedkd.balance_beta`, public data only, no privacy cost). 3 seeds each:

| β | Test acc | Macro-F1 | QWK | Referable acc | Val macro-F1 | Severe recall (test) |
|---|---|---|---|---|---|---|
| 0 (final, v8) | 0.804 ± 0.021 | 0.499 ± 0.045 | 0.862 ± 0.034 | 0.914 ± 0.004 | – | 0, 0, 0 |
| 0.5 | 0.796 ± 0.008 | 0.473 ± 0.024 | 0.866 ± 0.025 | 0.912 ± 0.005 | 0.484 ± 0.032 | 0, 0, 0 |
| 1.0 | 0.798 ± 0.014 | 0.492 ± 0.031 | 0.860 ± 0.037 | 0.915 ± 0.001 | 0.487 ± 0.027 | 0, 0, 0 |

No gain and Severe recall stays 0, so `balance_beta` stays 0 (code kept, off by default). Under DP
the rare grades are lost in the local training noise, before the server ever sees them; a
server-side reweighting can't recover a signal the nodes never sent. The final results are v8.

## Unchanged from the report

MobileViT-S (timm, ImageNet-pretrained); APTOS 2019; 3 nodes with Dirichlet(α = 0.5)
label skew; per-node camera profiles (clean / blur + low-res / colour shift); Ben Graham
preprocessing at 224 px; clipping C = 1.0; δ = 1e-5; ε_max = 10; T = 20 rounds; E = 2 local
epochs; AdamW lr 3e-4, wd 0.01; logit-only uplink (~20 KB per node per round); the
LogitUpdate / GlobalModelUpdate message contract; FedAvg and centralized baselines;
gradient-inversion attack test.

## Report numbers to correct

- MobileViT-S with a 5-class head has **4.94M** parameters (19.8 MB per FedAvg round), not
  5.6M / 22 MB; 5.6M includes the 1000-class ImageNet head.
- σ(19) = 1.5·e^(−0.07·19) ≈ **0.40**, not 0.35.
- Slide 5's "ε ≈ 8.4 @ 20 rounds" does not match the stated parameters (≈ 27–35).
- The ≥ 90% five-class accuracy target is above what this backbone reaches even centralized
  and without privacy (83.8%). Referable-DR accuracy (92% centralized) and QWK are the
  better-matched metrics for the paper.

## Paper runs (Kaggle v10)

All on the final configuration (FedLC τ = 0.25, best-val-round selection). Test set, `metrics.global`.

| Run | Seeds | Acc. | Macro-F1 | QWK | Referral | ε |
|---|---|---|---|---|---|---|
| FedKD + DP (ours, v8) | 42, 1, 2 | 0.804 ± 0.021 | 0.499 ± 0.045 | 0.862 ± 0.034 | 0.914 ± 0.004 | ≤ 8.95 |
| FedAvg + DP (`baselines.fedavg_dp=true`) | 42 | 0.795 | 0.472 | 0.839 | 0.916 | 8.95 |
| FedAvg | 42, 1, 2 | 0.829 ± 0.013 | 0.603 ± 0.027 | 0.883 ± 0.010 | 0.930 ± 0.009 | – |
| Centralized | 42, 1, 2 | 0.861 ± 0.021 | 0.713 ± 0.041 | 0.922 ± 0.028 | 0.939 ± 0.008 | – |

Budget sweep (seed 42, `dp.eps_max` = 2/4/6/10, ε actually spent): 1.55 → 0.797 acc / 0.851 QWK; 3.88 → 0.810 / 0.861; 5.99 → 0.805 / 0.876; 8.95 → 0.801 / 0.864. Accuracy saturates near ε ≈ 4.

Ablations (seed 42, ours = 0.801 / 0.493 / 0.864 / 0.908):
- no EyePACS pretraining (`model.init_checkpoint=null`): 0.551 / 0.255 / 0.380 / 0.681
- no FedLC (`fedlc.enabled=false`): 0.797 / 0.459 / 0.851 / 0.903
- sample-weighted logit averaging (`fedkd.aggregate_space=logits fedkd.node_weighting=samples`): 0.805 / 0.543 / 0.844 / 0.918. Higher macro-F1 (Mild recall 0.29) but lower QWK; vote kept because selection is by QWK.

GIA (max SSIM over 3 targets): FedKD logits 0.016, FedAvg gradients 0.010, DP gradients 0.009; small-CNN control 0.933 raw → 0.004 with DP.
