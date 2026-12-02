#!/bin/bash
#SBATCH -A did_robot_learning_359
#SBATCH --partition=gpuq
#SBATCH --exclude=gnode09,gnode14
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=07:00:00
#SBATCH --job-name=osvi_mix_offline
#SBATCH --output=mtlfd_adaptation/slurm_logs/mix_offline_%j.out
#SBATCH --export=ALL

set -euo pipefail

ROOT="/mnt/beegfs/f.demaio28/osvi_awda_finetune"
REPO="$ROOT/repos/osvi-awda"
FRAMEWORK="$ROOT/repos/Multi-Task-LFD-Training-Framework"

# Directory del checkpoint: specificarla al lancio
: "${CKPT_DIR:?Impostare CKPT_DIR prima di sbatch}"

CKPT_STEP="${CKPT_STEP:-4000}"
MAX_FILES_PER_TASK="${MAX_FILES_PER_TASK:-4}"
DEMO_INDEX="${DEMO_INDEX:-0}"
SEED="${SEED:-42}"

CONFIG="$CKPT_DIR/config.yaml"
CHECKPOINT="$CKPT_DIR/model_save-${CKPT_STEP}.pt"

ROBOT_ROOT="$ROOT/data/mix_dataset_test/agent"
DEMO_ROOT="$ROOT/data/mix_dataset/demo"

OUTPUT="${OUTPUT:-$ROOT/offline_debug_mix_${CKPT_STEP}}"

SCRIPT="$REPO/utils/offline_debug_firstframe_mix.py"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate osvi_mtlfd_fdemaio

export NUMBA_CUDA_USE_NVIDIA_BINDING=1
export CUDA_HOME="$ROOT/cuda117_toolkit"
export PYTHONPATH="$REPO:$FRAMEWORK/training:$FRAMEWORK/training/multi_task_il:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

cd "$REPO"

# Controlli preliminari
test -f "$SCRIPT"
test -f "$CONFIG"
test -f "$CHECKPOINT"
test -d "$ROBOT_ROOT"
test -d "$DEMO_ROOT"

mkdir -p "$OUTPUT"

echo "===== OSVI-AWDA MULTITASK OFFLINE INFERENCE ====="
echo "Job ID: ${SLURM_JOB_ID:-local}"
echo "Node: $(hostname)"
echo "Checkpoint: $CHECKPOINT"
echo "Config: $CONFIG"
echo "Robot root: $ROBOT_ROOT"
echo "Demo root: $DEMO_ROOT"
echo "Output: $OUTPUT"
echo "Max files per task: $MAX_FILES_PER_TASK"
echo "Demo index: $DEMO_INDEX"
echo "Task IDs: ${TASK_IDS:-ALL}"

nvidia-smi

CMD=(
    python -u "$SCRIPT"
    --config "$CONFIG"
    --checkpoint "$CHECKPOINT"
    --robot-root "$ROBOT_ROOT"
    --demo-root "$DEMO_ROOT"
    --output "$OUTPUT"
    --max-files-per-task "$MAX_FILES_PER_TASK"
    --demo-index "$DEMO_INDEX"
    --seed "$SEED"
    --device cuda:0
)

# TASK_IDS è una lista di ID separati da spazi
if [[ -n "${TASK_IDS:-}" ]]; then
    read -r -a SELECTED_TASKS <<< "$TASK_IDS"
    CMD+=(--task-ids "${SELECTED_TASKS[@]}")
fi

echo "===== START INFERENCE ====="

srun "${CMD[@]}"

echo
echo "===== RESULTS ====="

echo "Generated overlays:"
find "$OUTPUT" -name 'waypoints.png' | wc -l

echo "===== INFERENCE COMPLETED ====="