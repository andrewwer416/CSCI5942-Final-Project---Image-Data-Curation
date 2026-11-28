#!/bin/bash
#SBATCH --job-name=mega-D4P3-s5943
#SBATCH --account=ucb857_peak1
#SBATCH --partition=aa100
#SBATCH --qos=gpu-normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a100-40gb:1
#SBATCH --cpus-per-task=16
#SBATCH --time=12:00:00
#SBATCH --output=artifacts/logs/%x-%j.out
# ---------------------------------------------------------------------
# Follow-up run 20: caption_semantic_diversity__random_resized_crop, model seed 5943
# D4 x P3 replicate: same data and order as the seed-5942 run, only weight initialization differs.
# Exploratory: chosen after inspecting the round-2 val2017 results (round 3).
# 40 epochs at 640x640, batch 64; round-1 runs took 2.5-3 h on an Alpine A100, so 12 h leaves margin.
# Writes artifacts/runs/caption_semantic_diversity__random_resized_crop__seed5943/{run_config.json,metrics.jsonl,final.pt}.
# Refuses to start if that folder already holds a run; delete it to retry.
#
#   sbatch slurm/alpine/run_20_caption_semantic_diversity__random_resized_crop__seed5943.sbatch
# ---------------------------------------------------------------------
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/alpine/env.sh
run_training \
  --selection data/processed/selections/caption_semantic_k50_seed5942_n15000.jsonl \
  --preprocessing random_resized_crop \
  --model-seed 5943 \
  --output-dir artifacts/runs/caption_semantic_diversity__random_resized_crop__seed5943
