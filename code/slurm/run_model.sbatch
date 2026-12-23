#!/bin/bash
# One model on one A100 80GB (BF16, no quantisation).
# Weights are downloaded into the node's RAM disk (/dev/shm) at job start and deleted at the end, so the
# project's 250 GB disk quota on /ari is never touched by model weights.
# TRACK=lm|mt ; SPEED=1 also runs the serving/energy sweep ; ARCH=1 writes arch + tokenizer analysis.
# sbatch --export=ALL,MODEL=<hf id>,TAG=<name>,TRACK=lm[,SPEED=1][,TASKS=...] code/slurm/run_model.sbatch
#SBATCH -J bilge
##SBATCH -A <proje-hesabi>   # kendi hesabınızı yazıp baştaki # işaretlerinden birini silin
#SBATCH -p a100q
#SBATCH --gres=gpu:1
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 16
#SBATCH -t 1-00:00:00
#SBATCH -o logs/%x-%j.out
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
export EVAL_RESUME=1
source code/env.sh
source venv/bin/activate
export BENCH_DATA="$PWD/data"
# node-local model cache (RAM disk); compute nodes have internet access
export HF_HOME="/dev/shm/${USER}_hf_${SLURM_JOB_ID}"
export HF_HUB_ENABLE_HF_TRANSFER=1
mkdir -p "$HF_HOME"
cleanup() { rm -rf "$HF_HOME"; }
trap cleanup EXIT
df -h /dev/shm | tail -1
nvidia-smi --query-gpu=name,driver_version,memory.total,clocks.max.sm --format=csv
python -c "import torch,vllm,transformers;print('torch',torch.__version__,'vllm',vllm.__version__,'transformers',transformers.__version__,torch.cuda.get_device_name(0))"
echo "MODEL=$MODEL TAG=$TAG TRACK=$TRACK host=$(hostname) start=$(date -Is)"

t0=$(date +%s)
hf download "$MODEL" --exclude "*.gguf" --exclude "original/*" --exclude "consolidated*" --exclude "*.pth" >/dev/null
echo "download_seconds=$(( $(date +%s) - t0 )) size=$(du -sh $HF_HOME | cut -f1)"
export HF_HUB_OFFLINE=1
mkdir -p "results/$TAG"
if [ "${ARCH:-1}" = "1" ]; then
  python code/param_breakdown.py "results/$TAG/arch.json" "$MODEL" || true
  if [ "$TRACK" != "emb" ]; then HF_HUB_OFFLINE=0 python code/tokenizer_stats.py "results/$TAG/tokenizer.json" "$MODEL" || true; fi
fi
case "$TRACK" in
  lm)  python code/eval_lm.py --model "$MODEL" --out "results/$TAG/lm" --tasks "${TASKS:-all}" ${LM_EXTRA:-} ;;
  mt)  python code/eval_mt.py --model "$MODEL" --out "results/$TAG/mt" ;;
esac
if [ "${SPEED:-0}" = "1" ]; then
  python code/bench_speed.py --model "$MODEL" --out "results/$TAG/speed" ${SPEED_EXTRA:-}
fi
echo "end=$(date -Is)"
