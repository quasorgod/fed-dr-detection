---
title: RetinaNode
emoji: 👁️
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
short_description: Privacy-preserving federated DR screening (research demo)
---

# RetinaNode: diabetic retinopathy screening (research demo)

Grades a fundus photograph into five DR grades and decides referral (grade ≥ 2), with image-quality checks and a Grad-CAM heatmap. The model was trained with logit-only federated distillation and differentially private local training (ε ≤ 8.95, δ = 1e-5) across three simulated hospitals on APTOS 2019.

Research prototype, not a medical device. Do not upload real patient photos.

Code: https://github.com/quasorgod/fed-dr-detection
