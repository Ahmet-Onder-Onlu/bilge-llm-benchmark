#!/bin/bash
# Submit every benchmark job. Run from the work dir on the login node.
set -e
cd "$(dirname "$0")/.."
sub() { sbatch --parsable -J "$2" --export=ALL,MODEL="$1",TAG="$2",TRACK="$3",SPEED="${4:-1}" code/slurm/run_model.sbatch; }
# 9B language-model track (accuracy + speed)
for p in BILGEM-AI/Bilge-9B-base:bilge9b Qwen/Qwen3-8B-Base:qwen3_8b_base \
         google/gemma-2-9b:gemma2_9b ytu-ce-cosmos/Turkish-Gemma-9b-v0.1:turkish_gemma_9b dogukanvzr/Mergen-TR-Qwen3.5-9B:mergen_qwen35_9b; do
  echo "$p $(sub ${p%%:*} ${p##*:} lm 1)"
done
# 27B translation track (accuracy + speed)
for p in BILGEM-AI/Bilge-gemma3-27b-translate:bilge27_translate google/gemma-3-27b-it:gemma3_27b_it; do
  echo "$p $(sub ${p%%:*} ${p##*:} mt 1)"
done
