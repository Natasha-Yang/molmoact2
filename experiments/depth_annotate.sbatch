#!/bin/bash
# =============================================================================
# depth_annotate.sbatch — generate MolmoAct2 depth companion data on Fir
# =============================================================================
# Runs scripts/generate_depth_annotation.py on a GPU compute node to produce the
# depth/buffer codes needed for DEPTH fine-tuning (ENABLE_DEPTH=1 in finetune.sbatch,
# starting from allenai/MolmoAct2-Think).
#
# WHY A GPU JOB (not the login node):
#   On the login node the script falls back to device=cpu and the CPU matmuls hit
#   the AOCL/libblis OpenMP abort:
#     "libblis: A different number of threads was created than was requested. Aborting."
#   On a GPU node the depth + VAE models run on CUDA (fast), and we also pin the BLAS/
#   OpenMP thread counts below so the remaining CPU ops can't trigger that abort.
#
# OUTPUT: ${LEROBOT_DEPTH_DATA_ROOT}/<dataset_basename>  (e.g. .../depth_data/robotwin_lerobot_dataset)
#   which is exactly where training looks up depth data. Writes `buffer_codes` with
#   100 entries per image (matches the trainer default --num_depth_tokens_per_image=100).
#
# PREREQS (already satisfied from the earlier login-node run, which cached them):
#   - dataset at $LEROBOT_DATA_ROOT/NatashaYang/robotwin_lerobot_dataset
#   - depth + VAE checkpoints from allenai/MolmoAct-7B-D-0812 in $HF_HOME
#
# SUBMIT:  sbatch experiments/depth_annotate.sbatch
# WATCH:   squeue --me   |   tail -f experiments/depth_<jobid>.out
# =============================================================================

# ----------------------------- SLURM directives ------------------------------
#SBATCH --job-name=ma2-depth
#SBATCH --account=def-florian7_gpu
#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3_3g.40gb:1   # a MIG slice is plenty (DepthAnything-V2 vitb is small;
                                                     # 1g.10gb/2g.20gb also work and schedule faster)
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=01:00:00                              # 43 parquet files on one H100 is minutes; pad for safety
#SBATCH --output=/project/6028519/natashay/molmoact2/experiments/depth_%j.out

set -eo pipefail

# ============================== CONFIG (edit me) ==============================
DATASET="${LEROBOT_DATA_ROOT:-/project/6028519/natashay/lerobot/data}/NatashaYang/robotwin_lerobot_dataset"
CAMERA_KEY="observation.images.cam_high"      # third-person view to annotate (aloha cams: cam_high/cam_left_wrist/cam_right_wrist)
NUM_WORKERS=4                                  # CPU workers for per-episode image/video decode
BATCH_SIZE=1                                   # 1 = "exact" (matches the released pipeline); >1 is faster but approximate
OVERWRITE=1                                    # 1 -> --overwrite (clean regen; the login-node run aborted at file 1/43)
# To shard across multiple jobs, submit as an array and pass --num-shards/--shard-index (see end of file).
# =============================================================================


# ------------------------- Environment (modules + venv) ----------------------
cd /project/6028519/natashay/molmoact2/experiments
source env.fir.sh                              # modules (incl. opencv for cv2) + venv + HF_HOME/LEROBOT_*_ROOT

# --- libblis/AOCL OpenMP abort fix: force single-threaded CPU BLAS. The heavy
#     compute is on the GPU, so this only affects light CPU ops and prevents the
#     "different number of threads was created than was requested" abort. ---
export OMP_NUM_THREADS=1
export BLIS_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

# Read the dataset + depth/VAE checkpoints from local cache (compute nodes are offline).
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1

# ------------------------------ Pre-flight -----------------------------------
if [[ ! -d "$DATASET" ]]; then
  echo "ERROR: dataset not found at $DATASET (download it on the login node first)." >&2
  exit 3
fi
python - <<'PY' || { echo ">>> Cache the depth models on the LOGIN node: hf download allenai/MolmoAct-7B-D-0812 depth_anything_v2_vitb.pth vae-final.pt"; exit 3; }
from huggingface_hub import try_to_load_from_cache
miss = [f for f in ("depth_anything_v2_vitb.pth", "vae-final.pt")
        if try_to_load_from_cache("allenai/MolmoAct-7B-D-0812", f) is None]
if miss:
    print("Missing depth checkpoints from HF cache:", miss); raise SystemExit(1)
print("Pre-flight OK: depth + VAE checkpoints present in HF cache.")
PY

echo "=== node: $(hostname) | dataset=$DATASET | camera=$CAMERA_KEY ===" && nvidia-smi

# ------------------------------- Run -----------------------------------------
EXTRA=()
[[ "$OVERWRITE" == "1" ]] && EXTRA+=(--overwrite)

python scripts/generate_depth_annotation.py \
  "$DATASET" \
  --camera-key "$CAMERA_KEY" \
  --num-workers "$NUM_WORKERS" \
  --batch-size "$BATCH_SIZE" \
  "${EXTRA[@]}"

echo "=== DEPTH ANNOTATION EXIT CODE: $? | output under ${LEROBOT_DEPTH_DATA_ROOT} ==="

# -----------------------------------------------------------------------------
# OPTIONAL — shard across N parallel jobs (faster for large datasets):
#   sbatch --array=0-3 experiments/depth_annotate.sbatch
# and append to the python call:
#   --num-shards "${SLURM_ARRAY_TASK_COUNT:-1}" --shard-index "${SLURM_ARRAY_TASK_ID:-0}"
# -----------------------------------------------------------------------------
