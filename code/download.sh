#!/bin/bash
# Usage: bash code/download.sh <repo_id> [more repo ids]   (login node; weights only, no GGUF / original dirs)
set -euo pipefail
cd "$(dirname "$0")/.."
source code/env.sh
source venv/bin/activate
export HF_HUB_ENABLE_HF_TRANSFER=1
for repo in "$@"; do
  echo "[download] $repo $(date -Is)"
  hf download "$repo" --exclude "*.gguf" --exclude "original/*" --exclude "consolidated*" --exclude "*.pth" >/dev/null
  echo "[download] ok $repo"
done
du -sh "$BENCH_ROOT/hf" || true
