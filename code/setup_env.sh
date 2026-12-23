#!/bin/bash
# One-time environment build on the login node.
set -euo pipefail
cd "$(dirname "$0")/.."
source code/env.sh
if [ ! -x "$BENCH_ROOT/uv/bin/uv" ]; then
  curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$BENCH_ROOT/uv/bin" UV_NO_MODIFY_PATH=1 sh
fi
export UV_HTTP_TIMEOUT=600
uv venv -p 3.12 venv
source venv/bin/activate
uv pip install "https://github.com/vllm-project/vllm/releases/download/v0.32.0/vllm-0.32.0%2Bcu129-cp38-abi3-manylinux_2_28_x86_64.whl" \
  --extra-index-url https://download.pytorch.org/whl/cu129 --index-strategy unsafe-best-match
uv pip install pandas pyarrow datasets sacrebleu hf_transfer matplotlib scipy scikit-learn sentencepiece tiktoken protobuf \
  --extra-index-url https://download.pytorch.org/whl/cu129 --index-strategy unsafe-best-match
python - <<'PY'
import torch, vllm, transformers
print("torch", torch.__version__, torch.version.cuda, "vllm", vllm.__version__, "transformers", transformers.__version__)
PY
echo SETUP_DONE
