#!/bin/bash
#SBATCH -A did_robot_learning_359
#SBATCH --partition=gpuq
#SBATCH --exclude=gnode09,gnode14
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=07:00:00
#SBATCH --job-name=osvi_nut_offline_58k
#SBATCH --output=mtlfd_adaptation/slurm_logs/nut_offline_58000_%j.out
#SBATCH --export=ALL

set -euo pipefail

ROOT="/mnt/beegfs/f.demaio28/osvi_awda_finetune"
REPO="$ROOT/repos/osvi-awda"
FRAMEWORK="$ROOT/repos/Multi-Task-LFD-Training-Framework"

CKPT_DIR="$ROOT/checkpoints/nut_assembly_human_training/nut_assembly_human_only_heldout_0_4_8/osvi_mtlfd_ckpt-1793893283"
CONFIG="$CKPT_DIR/config.yaml"
CHECKPOINT="$CKPT_DIR/model_save-4000.pt"

ROBOT_ROOT="$ROOT/data/nut_assembly_test/nut_assembly"
DEMO_ROOT="$ROOT/data/nut_assembly/nut_assembly_demo"
OUTPUT="$ROOT/offline_debug_nut_4000"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate osvi_mtlfd_fdemaio

export NUMBA_CUDA_USE_NVIDIA_BINDING=1
export CUDA_HOME="$ROOT/cuda117_toolkit"

export PYTHONPATH="$REPO:$FRAMEWORK/training:$FRAMEWORK/training/multi_task_il"
export PYTHONUNBUFFERED=1

cd "$REPO"

# Se i task sono direttamente dentro nut_assembly_test
if [ ! -d "$ROBOT_ROOT" ]; then
    ROBOT_ROOT="$ROOT/data/nut_assembly_test"
fi

# Individua lo script offline nel repository
SCRIPT="/mnt/beegfs/f.demaio28/osvi_awda_finetune/repos/osvi-awda/utils/offline_debug_firstframe_nut.py"

# Controlli preliminari
test -n "$SCRIPT"
test -f "$SCRIPT"
test -f "$CONFIG"
test -f "$CHECKPOINT"
test -d "$ROBOT_ROOT"
test -d "$DEMO_ROOT"

mkdir -p "$OUTPUT"

echo "===== OSVI-AWDA NUT ASSEMBLY OFFLINE INFERENCE ====="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "Script: $SCRIPT"
echo "Config: $CONFIG"
echo "Checkpoint: $CHECKPOINT"
echo "Robot root: $ROBOT_ROOT"
echo "Demo root: $DEMO_ROOT"
echo "Output: $OUTPUT"
echo

echo "===== TRAIETTORIE ROBOT ====="
find "$ROBOT_ROOT" -type f -name '*.pkl' | sort
echo

echo "===== NUMERO TRAIETTORIE ====="
find "$ROBOT_ROOT" -type f -name '*.pkl' | wc -l
echo

nvidia-smi

echo "===== START INFERENCE ====="

python -u "$SCRIPT" \
    --config "$CONFIG" \
    --checkpoint "$CHECKPOINT" \
    --robot-root "$ROBOT_ROOT" \
    --demo-root "$DEMO_ROOT" \
    --output "$OUTPUT" \
    --max-files 0 \
    --demo-index 0 \
    --seed 42 \
    --device cuda:0

echo
echo "===== RISULTATI ====="
echo "Overlay generati:"
find "$OUTPUT" -name 'waypoints.png' | wc -l

echo "===== INFERENCE COMPLETED ====="
