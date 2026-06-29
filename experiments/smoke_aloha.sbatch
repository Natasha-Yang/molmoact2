#!/bin/bash
#SBATCH --job-name=ma2-aloha-smoke
#SBATCH --account=def-florian7_gpu
#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3_3g.40gb:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=/project/6028519/natashay/molmoact2/experiments/smoke_aloha_%j.out

set -eo pipefail
cd /project/6028519/natashay/molmoact2/experiments
source env.fir.sh

# Run fully offline from the pre-cached HF model + dataset (Fir compute nodes have no internet).
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
# Disable W&B without needing credentials. Dummy project/entity satisfy the OmegaConf
# ${oc.env:WANDB_*} interpolation in the train config; WANDB_MODE=disabled makes wandb a no-op.
export WANDB_MODE=disabled
export WANDB_PROJECT=smoke
export WANDB_ENTITY=smoke
export TOKENIZERS_PARALLELISM=false

export EXP_NAME="molmoact2-aloha-smoke"

echo "=== node: $(hostname) ===" && nvidia-smi

# NOTE: NOT using --debug=true (it would null the checkpoint and shrink the model to 4 layers).
# This loads the real allenai/MolmoAct2 checkpoint and the aloha mixture (NatashaYang/robotwin_lerobot_dataset).
torchrun --standalone --nproc-per-node=1 \
  launch_scripts/train_lerobot.py \
  allenai/MolmoAct2 \
  aloha \
  --max_duration=20 \
  --device_batch_size=1 \
  --global_batch_size=1 \
  --num_workers=0 --pin_memory=false \
  --save_folder="checkpoints/smoke/${EXP_NAME}" \
  --packing=false \
  --dynamic_seq_len=true \
  --ft_vlm=false \
  --ft_action_expert=true \
  --ft_embedding=none

echo "=== SMOKE TEST EXIT CODE: $? ==="
