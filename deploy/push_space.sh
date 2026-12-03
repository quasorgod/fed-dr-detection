#!/usr/bin/env bash
# Publish RetinaNode as a Hugging Face Space (Docker, free CPU).
# Usage:  bash deploy/push_space.sh <hf-username>/retinanode
# First time only: .venv/bin/hf auth login   (paste a WRITE token from huggingface.co/settings/tokens)
set -euo pipefail
SPACE="${1:?usage: bash deploy/push_space.sh <hf-username>/<space-name>}"
cd "$(dirname "$0")/.."
[ -f checkpoints/global_final.pt ] || { echo "checkpoints/global_final.pt is missing"; exit 1; }
HF=${HF:-.venv/bin/hf}; [ -x "$HF" ] || .venv/bin/pip install -q -U "huggingface_hub>=1.0"
OUT=$(mktemp -d)
cp -r app common configs Dockerfile requirements-deploy.txt "$OUT"/
mkdir -p "$OUT/checkpoints" && cp checkpoints/global_final.pt "$OUT/checkpoints/"
cp deploy/space_README.md "$OUT/README.md"
cp .dockerignore "$OUT/" 2>/dev/null || true
# public demo: show the "do not upload patient data" banner
sed -i 's/PYTHONUNBUFFERED=1/PYTHONUNBUFFERED=1 FEDDR_DEMO=1 FEDDR_HOSPITAL="Public demo"/' "$OUT/Dockerfile"
find "$OUT" -name __pycache__ -prune -exec rm -rf {} +
$HF repos create "$SPACE" --type space --space-sdk docker --public --exist-ok
$HF upload "$SPACE" "$OUT" . --repo-type space --commit-message "Deploy RetinaNode"
echo "staged in $OUT"
echo; echo "Building now. Open: https://huggingface.co/spaces/$SPACE  (first build takes ~5 min)"
