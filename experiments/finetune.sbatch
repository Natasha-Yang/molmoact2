#!/bin/bash
# =============================================================================
# finetune.sbatch — MolmoAct2 fine-tuning on the Alliance "Fir" cluster
# =============================================================================
# Reusable SLURM template for the experiments/ olmo trainer
# (launch_scripts/train_lerobot.py). Derived from the verified aloha smoke run.
#
# QUICK START
#   1. Edit the CONFIG block below (mixture, mode, hyper-params, resources).
#   2. Make sure the assets are cached (Fir compute nodes have NO internet):
#        source experiments/env.fir.sh
#        hf download "$CHECKPOINT"                                   # start checkpoint (~22 GB)
#        hf download "<user>/<dataset>" --repo-type dataset \
#            --local-dir "$LEROBOT_DATA_ROOT/<user>/<dataset>"       # the LeRobot dataset
#        hf download Qwen/Qwen3-4B \
#            tokenizer.json tokenizer_config.json vocab.json merges.txt \
#            special_tokens_map.json config.json generation_config.json   # base tokenizer
#      (The pre-flight check near the bottom will tell you if anything is missing.)
#   3. Submit:   sbatch experiments/finetune.sbatch
#      Watch:    squeue --me        |   tail -f experiments/ft_<jobid>.out
#
# NOTE: a new mixture must first be registered in
#       launch_scripts/data_mixtures.py (see experiments/README.md). Built-in
#       mixtures: pre_post_train, droid, libero, libero_goal, yam, so100_so101, aloha.
# =============================================================================

# ----------------------------- SLURM directives ------------------------------
# Edit these for your job. GPU type MUST be named on Fir.
#SBATCH --job-name=ma2-finetune
#SBATCH --account=def-florian7_gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=h100:2
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=/project/6028519/natashay/molmoact2/experiments/ft_%j.out

set -eo pipefail

# ============================== CONFIG (edit me) ==============================
EXP_NAME="molmoact2-aloha-loraft"              # run name -> checkpoints/finetune/$EXP_NAME
CHECKPOINT="allenai/MolmoAct2-Think"
MIXTURE="aloha"                               
GPUS_PER_NODE=2                               # MUST equal the number of GPUs requested above

FT_MODE="lora"

# --- training schedule / batch ---
MAX_DURATION=30000
DEVICE_BATCH_SIZE=2                           # per-GPU micro-batch
GLOBAL_BATCH_SIZE=64                          # must be divisible by DEVICE_BATCH_SIZE * GPUS_PER_NODE * NNODES
SAVE_INTERVAL=1000
KEEP_CHECKPOINTS=20
SEQ_LEN=2100                                  # fixed sequence length used when packing (depth mode); ignored otherwise

# --- W&B (set USE_WANDB=1 and export WANDB_API_KEY to log to Weights & Biases) ---
USE_WANDB=0
WANDB_PROJECT_NAME="molmoact2"
WANDB_ENTITY_NAME=""natashayang04-university-of-toronto""

ENABLE_DEPTH=1
# =============================================================================


# ------------------------- Environment (modules + venv) ----------------------
cd /project/6028519/natashay/molmoact2/experiments
# env.fir.sh loads StdEnv/2023 gcc python/3.12 arrow opencv mujoco cuda/12.6, activates
# .venv-ft, and exports HF_HOME / LEROBOT_DATA_ROOT / PYTHONPATH / etc.
source env.fir.sh

# Threads for the dataloader workers (one launcher task owns all CPUs on the node).
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export TOKENIZERS_PARALLELISM=false

# Fir compute nodes are offline: read the model/dataset/tokenizer from the local HF cache.
# (If you ever run on an internet-connected node, set these to 0 to allow live downloads.)
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1

# Run eager (no torch.compile). Fir's torch 2.9.1 inductor backend fails to compile the
# vision connector under LoRA ("Node ... was invalid, but is output"). Compile is only a
# speed optimization, so disabling it is safe. Only the depth/packing path compiles at all
# (non-depth uses dynamic seq len, which already skips compile). To re-enable later, drop
# this line (and optionally pass --model.vision_backbone.compile_connector=null instead).
export TORCHDYNAMO_DISABLE=1

# W&B: either log for real, or fully disable without needing credentials.
if [[ "$USE_WANDB" == "1" ]]; then
  export WANDB_MODE=online
  export WANDB_PROJECT="$WANDB_PROJECT_NAME"
  export WANDB_ENTITY="$WANDB_ENTITY_NAME"
  # export WANDB_API_KEY=...   # set in your shell before sbatch, or here
else
  # WANDB_MODE=disabled makes wandb a no-op; dummy project/entity satisfy the
  # ${oc.env:WANDB_*} interpolation in the train config.
  export WANDB_MODE=disabled
  export WANDB_PROJECT=disabled
  export WANDB_ENTITY=disabled
fi

NNODES="${SLURM_NNODES:-1}"

# ------------------------------ Sanity checks --------------------------------
# global_batch_size must split evenly across all data-parallel workers.
WORLD_SIZE=$(( GPUS_PER_NODE * NNODES ))
if (( GLOBAL_BATCH_SIZE % (DEVICE_BATCH_SIZE * WORLD_SIZE) != 0 )); then
  echo "ERROR: GLOBAL_BATCH_SIZE ($GLOBAL_BATCH_SIZE) must be divisible by " \
       "DEVICE_BATCH_SIZE*GPUS*NODES ($((DEVICE_BATCH_SIZE * WORLD_SIZE)))." >&2
  exit 2
fi

# Pre-flight: when offline, fail fast with a clear message if assets aren't cached.
if [[ "$HF_HUB_OFFLINE" == "1" ]]; then
  python - "$CHECKPOINT" <<'PY' || { echo ">>> Pre-download missing assets on the LOGIN node (see header), then resubmit."; exit 3; }
import sys
from huggingface_hub import try_to_load_from_cache
ckpt = sys.argv[1]
missing = []
# The base tokenizer olmo builds at model-construction time — easy to forget.
# NOTE: Qwen3-4B ships a BPE tokenizer (vocab.json + merges.txt + tokenizer_config.json) and has
# NO tokenizer.json, so check tokenizer_config.json (present) to avoid a false "missing" negative.
if "/" in ckpt and try_to_load_from_cache("Qwen/Qwen3-4B", "tokenizer_config.json") is None:
    missing.append("Qwen/Qwen3-4B (base tokenizer)")
# The start checkpoint config (only checkable for HF ids, not local paths/URLs).
if "/" in ckpt and "://" not in ckpt and try_to_load_from_cache(ckpt, "config.json") is None:
    missing.append(f"{ckpt} (start checkpoint)")
if missing:
    print("Missing from HF cache:", *missing, sep="\n  - ")
    sys.exit(1)
print("Pre-flight OK: base tokenizer + checkpoint present in HF cache.")
PY
fi

echo "=== node: $(hostname) | GPUs/node=$GPUS_PER_NODE nodes=$NNODES | mode=$FT_MODE ==="
nvidia-smi

# --------------------------- Per-mode training flags -------------------------
COMMON_FLAGS=(
  --max_duration="$MAX_DURATION"
  --device_batch_size="$DEVICE_BATCH_SIZE"
  --global_batch_size="$GLOBAL_BATCH_SIZE"
  --num_workers=4 --pin_memory=true
  --data.timeout=900
  --save_interval="$SAVE_INTERVAL"
  --save_num_checkpoints_to_keep="$KEEP_CHECKPOINTS"
  --save_folder="checkpoints/finetune/${EXP_NAME}"
)

# Sequence packing:
#   - Non-depth new-dataset FT: no packing + dynamic sequence length (lighter, simplest).
#   - Depth reasoning: REQUIRES --packing=true. Depth mixes action-only and depth+action
#     examples in a batch; only the packed collator handles that. With --packing=false the
#     dense collator demands depth_updated_mask on all-or-none of the batch and crashes
#     ("Examples in batch are missing key 'depth_updated_mask'"). Packing needs a fixed --seq_len.
if [[ "$ENABLE_DEPTH" == "1" ]]; then
  COMMON_FLAGS+=( --packing=true --seq_len="${SEQ_LEN:-2100}" --dynamic_seq_len=false )
else
  COMMON_FLAGS+=( --packing=false --dynamic_seq_len=true )
fi

case "$FT_MODE" in
  full)
    # Full fine-tuning: VLM + vision tower + connector + LM head + action expert.
    MODE_FLAGS=(
      --ft_vlm=true --ft_action_expert=true --ft_embedding=lm_head --lora_enable=false
      --llm_learning_rate=1e-5 --vit_learning_rate=5e-6
      --connector_learning_rate=5e-6 --action_expert_learning_rate=5e-5
    )
    ;;
  lora)
    # LoRA on the VLM path + full action-expert training. Good for small/similar datasets.
    MODE_FLAGS=(
      --ft_vlm=true --ft_action_expert=true --ft_embedding=lm_head
      --lora_enable=true --lora_rank=64
      --llm_learning_rate=5e-5 --vit_learning_rate=5e-5
      --connector_learning_rate=5e-5 --action_expert_learning_rate=5e-5
    )
    ;;
  ae_only)
    # Action-expert-only: freeze VLM/vision/connector/embeddings, train only the control head.
    MODE_FLAGS=(
      --ft_vlm=false --ft_action_expert=true --ft_embedding=none --lora_enable=false
      --action_expert_learning_rate=5e-5
    )
    ;;
  *)
    echo "ERROR: FT_MODE must be one of: full | lora | ae_only" >&2; exit 2 ;;
esac

# Optional depth-reasoning flags (start from allenai/MolmoAct2-Think).
DEPTH_FLAGS=()
if [[ "$ENABLE_DEPTH" == "1" ]]; then
  DEPTH_FLAGS=(
    --enable_depth_reasoning=true
    --num_depth_tokens=128 --num_depth_tokens_per_image=100
    --depth_code_input_noise_rate=0.1
    --style_robot_action=1.0 --style_robot_depth=0.0 --style_robot_depth_action=1.0
  )
fi

# W&B flags consumed by the trainer (no-ops when WANDB_MODE=disabled).
WANDB_FLAGS=( --wandb.name="$EXP_NAME" --wandb.project="$WANDB_PROJECT" --wandb.entity="$WANDB_ENTITY" )

# ------------------------------- Launch --------------------------------------
# Single node: torchrun --standalone spins up one worker per GPU.
# MULTI-NODE: drop --standalone and use SLURM-aware rendezvous, launched via srun, e.g.
#   srun torchrun --nnodes="$SLURM_NNODES" --nproc-per-node="$GPUS_PER_NODE" \
#        --rdzv-backend=c10d --rdzv-id="$SLURM_JOB_ID" \
#        --rdzv-endpoint="$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1):29500" ...
torchrun --standalone --nproc-per-node="$GPUS_PER_NODE" \
  launch_scripts/train_lerobot.py \
  "$CHECKPOINT" \
  "$MIXTURE" \
  "${COMMON_FLAGS[@]}" \
  "${MODE_FLAGS[@]}" \
  "${DEPTH_FLAGS[@]}" \
  "${WANDB_FLAGS[@]}"

echo "=== FINE-TUNE EXIT CODE: $? | checkpoints under checkpoints/finetune/${EXP_NAME} ==="
