#!/bin/bash
# Provenance tests for Bilge-9B-base: weight similarity against same-shaped open checkpoints.
#SBATCH -J provenance
##SBATCH -A <proje-hesabi>   # kendi hesabınızı yazıp baştaki # işaretlerinden birini silin
#SBATCH -p h200q
#SBATCH --exclusive   # bu bölümde GPU, gres olarak tanımlı değil
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 16
#SBATCH -t 03:00:00
#SBATCH -o logs/%x-%j.out
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source code/env.sh
source venv/bin/activate
export HF_HOME="/dev/shm/${USER}_hf_${SLURM_JOB_ID}"
export HF_HUB_ENABLE_HF_TRANSFER=1
mkdir -p "$HF_HOME" results/provenance
cleanup() { rm -rf "$HF_HOME"; }
trap cleanup EXIT
echo "host=$(hostname) start=$(date -Is)"
declare -A M=(
  [bilge]=BILGEM-AI/Bilge-9B-base
  [qwen3_base]=Qwen/Qwen3-8B-Base
  [deepseek_r1_qwen3]=deepseek-ai/DeepSeek-R1-0528-Qwen3-8B
  [deepseek_r1_llama]=deepseek-ai/DeepSeek-R1-Distill-Llama-8B
)
declare -A P
for k in bilge qwen3_base deepseek_r1_qwen3 deepseek_r1_llama; do
  P[$k]=$(hf download "${M[$k]}" --include "*.safetensors" --include "*.json" 2>/dev/null | tail -1 | sed "s/.*path: *//")
  echo "$k -> ${P[$k]} $(du -sh ${P[$k]} | cut -f1)"
done
export HF_HUB_OFFLINE=1
python code/weight_probe.py results/provenance/weights.json \
  bilge="${P[bilge]}" qwen3_base="${P[qwen3_base]}" deepseek_r1_qwen3="${P[deepseek_r1_qwen3]}" deepseek_r1_llama="${P[deepseek_r1_llama]}"
echo "end=$(date -Is)"
