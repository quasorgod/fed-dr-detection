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
