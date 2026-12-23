# Source on the cluster. Every cache stays inside the work dir.
export BENCH_ROOT="${BENCH_ROOT:-$HOME/bilge-bench}"
export PATH="$BENCH_ROOT/uv/bin:$PATH"
export UV_CACHE_DIR="$BENCH_ROOT/cache/uv"
export UV_PYTHON_INSTALL_DIR="$BENCH_ROOT/uv/python"
export XDG_CACHE_HOME="$BENCH_ROOT/cache"
export XDG_CONFIG_HOME="$BENCH_ROOT/config"
export HF_HOME="$BENCH_ROOT/hf"
export HF_TOKEN_PATH="$HOME/.cache/huggingface/token"
export HF_DATASETS_CACHE="$BENCH_ROOT/hf/datasets"
export VLLM_CACHE_ROOT="$BENCH_ROOT/cache/vllm"
export VLLM_CONFIG_ROOT="$BENCH_ROOT/config/vllm"
export TRITON_CACHE_DIR="$BENCH_ROOT/cache/triton"
export TORCHINDUCTOR_CACHE_DIR="$BENCH_ROOT/cache/inductor"
export FLASHINFER_WORKSPACE_BASE="$BENCH_ROOT/cache"
export CUDA_CACHE_PATH="$BENCH_ROOT/cache/nv"
export TMPDIR="$BENCH_ROOT/scratch"
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 HF_HUB_DISABLE_TELEMETRY=1
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
# FlashInfer would JIT its sampler with the node's old nvcc; use vLLM's PyTorch sampler.
export VLLM_USE_FLASHINFER_SAMPLER=0
export VLLM_WORKER_MULTIPROC_METHOD=spawn
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$XDG_CONFIG_HOME" "$HF_HOME"
