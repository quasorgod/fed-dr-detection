# Privacy-Preserving Federated Learning for Decentralized Diabetic Retinopathy Detection

Major Project (NMIT CSE, AY 2026–27): Miriyala Anirudh (1NT23CS132), Daram Manohar Reddy (1NT23CS051),
K Mallikarjun (1NT23CS096), Maddineni Pavan Teja (1NT23CS123). Guide: Mr. Anand Kumar Y C.

Three simulated hospitals train MobileViT-S on their own APTOS 2019 fundus images under **adaptive
differential privacy**. They share **only logits on a public batch** (FedKD). The server calibrates
those logits for class imbalance (FedLC) and distils a global model. Raw images, weights and
gradients never leave a hospital.

```
 Hospital node k (×3)                                   Central server
 ─────────────────────────                              ───────────────────────────
 FR1 partition + camera profile                         FedKD: z̄ = Σ (n_k/n) z_k
 MobileViT-S, E local epochs                            FedLC: z̃ = z̄ − τ·log p
 DP-SGD: clip C=1, noise σ(t)=σ0·e^(−λt) ──logits──▶    KD distill on public batch
 RDP accountant (ε, δ)              ≈20 KB/round        ◀── broadcast global model
```

## Layout (report Section 7.4)

| Folder | Req | What |
|---|---|---|
| `partitioning/` | FR1 | Dirichlet(α=0.5) split, stratified 80/20, KL / L1 heterogeneity metrics |
| `nodes/` | FR2 | `HospitalNode`, `AdaptivePrivacyConfig`, `GradientPrivacyManager` (DP-SGD + RDP) |
| `server/` | FR3, FR4 | `FedKDServer`, `FedKDLoss`, FedKD aggregation, FedLC calibration |
| `orchestrator/` | FR5 | `FLOrchestrator` round loop, message contracts, FedAvg + centralized baselines |
| `eval/` | FR6, NFR1 | metrics (acc, macro-F1, QWK, per-class, confusion matrix), gradient inversion attack, test-case report |
| `common/` | – | config, data pipeline (Ben Graham, camera profiles, caching), DP-compatible model |
| `configs/` | NFR4, NFR6 | `default.yaml` (report values), `four_nodes.yaml`, `smoke.yaml` |
| `tests/` | all | pytest, one test per TC-ID where it can run without a GPU |
| `notebooks/kaggle_run.ipynb` | NFR7 | the full experiment, start to finish, on free Kaggle GPU |

## Run

```bash
pip install -r requirements.txt
python -m pytest -q tests                              # ~5 min CPU
python main.py fl --config configs/smoke.yaml          # 20 s CPU sanity run (synthetic data)

# real experiments (Kaggle — see notebooks/kaggle_run.ipynb)
python main.py fl          --config configs/default.yaml
python main.py fl          --config configs/default.yaml --set fedlc.enabled=false --name fedkd_dp_nolc
python main.py centralized --config configs/default.yaml
python main.py fedavg      --config configs/default.yaml
python main.py gia         --config configs/default.yaml --checkpoint checkpoints/fedkd_dp_report/global_final.pt
python main.py fl          --config configs/four_nodes.yaml --set train.rounds=2
python main.py report      --runs results/*            # -> results/test_case_report.md
```

Any config value can be overridden with `--set key.sub=value`.

## Outputs

`results/<run>/`: `rounds.csv` (per round: σ, ε per node, losses, acc, macro-F1, QWK, minority recall,
bytes sent, time, VRAM), `final_metrics.json`, `curves.png`, `confusion_matrix.png`,
`partitions/partition_assignments.json`, `partitions/heterogeneity_metrics.json`,
`config_used.yaml`. Checkpoints go to `checkpoints/<run>/round_{t}.pt` and `global_final.pt`.

## Design changes vs the report

See **CHANGES.md** for every deviation from the Phase-2 report, with the reason and the
measured evidence. `configs/report_original.yaml` reproduces the report exactly.

## Implementation notes

- **DP-SGD engine.** MobileViT folds image patches into the batch dimension inside its transformer
  blocks, so Opacus' per-layer hooks compute wrong per-sample gradients. We compute exact per-sample
  gradients of the whole model with `torch.func.vmap` (checked against autograd in the tests). Opacus
  still provides Poisson sampling (`DPDataLoader`) and Rényi-DP accounting (`RDPAccountant`).
- **BatchNorm → GroupNorm.** DP-SGD can't use BatchNorm, so every BN layer is swapped for GroupNorm,
  keeping the pretrained affine weights.
- **ε_max is enforced before a round.** If the next round would push any node past ε_max, training
  stops (FR5: "until convergence or ε_max").
- **Public batch.** 1,000 unlabeled APTOS *test* images, so FR1's 3,662-image split is untouched.
  1000 × 5 × fp32 = 20,000 B per node per round.
- **Payload** is measured as the raw bytes of every field in the message, using the same rule for
  FedKD and FedAvg.

## Hospital app (RetinaNode)

A small web app that runs on a hospital PC. Photos and records never leave that computer.

```bash
pip install -r requirements.txt -r requirements-app.txt
FEDDR_CHECKPOINT=checkpoints/global_final.pt FEDDR_HOSPITAL="Hospital 1" python -m app.server
# open http://127.0.0.1:8000
```

- **Screen a patient**: upload one or more fundus photos. You get the DR grade (0–4), refer / don't refer, a Grad-CAM heatmap, and image-quality checks.
- **Screenings**: a local worklist (SQLite in `app_data/`) with a referral filter and printable reports.
- **Federated training / Privacy**: this node's training stats, rounds, comparison with baselines, payload size and the gradient-inversion test. These pages read `app/data/federation.json`, built by `python -m app.build_dashboard --main results/<run> ...`.

With no checkpoint the app runs in demo mode with untrained weights, and it says so in the sidebar.

## Deployment

The deployed app runs the trained model with **onnxruntime, no PyTorch** (~230 MB RAM, ~0.1 s per photo on CPU). `checkpoints/global_final.onnx` is exported from `global_final.pt` with `python scripts/export_onnx.py`; Grad-CAM is computed in closed form (avg-pool + linear head), and `tests/test_onnx_grader.py` checks it matches the PyTorch grader.

**Public demo (Render, free, no card).** Push this repo to GitHub, then on render.com: *New → Blueprint →* pick the repo. `render.yaml` creates a free Docker web service with the "do not upload patient data" banner. Free services sleep after 15 min idle (first request then takes ~1 min) and uploads are wiped on restart.

**Hospital PC (offline, Docker).** Screenings are kept in a Docker volume and the app listens on this PC only.

```bash
docker compose up -d --build                # then open http://localhost:8000
```

Without Docker: `python -m venv .venv && .venv/bin/pip install -r requirements-deploy.txt && .venv/bin/python -m app.server`.
