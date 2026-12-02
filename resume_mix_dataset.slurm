#!/bin/bash
#SBATCH -A did_robot_learning_359
#SBATCH --partition=gpuq
#SBATCH --exclude=gnode09,gnode14
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=07:00:00
#SBATCH --job-name=osvi_mix_resume
#SBATCH --output=mtlfd_adaptation/slurm_logs/mix_resume_%j.out
#SBATCH --export=ALL

set -euo pipefail

ROOT="/mnt/beegfs/f.demaio28/osvi_awda_finetune"
REPO="$ROOT/repos/osvi-awda"
FRAMEWORK="$ROOT/repos/Multi-Task-LFD-Training-Framework"

CKPT_DIR="$ROOT/checkpoints/mix_dataset_human_training/mix_dataset_human_multitask/osvi_mtlfd_ckpt-1794837057"
CHECKPOINT="$CKPT_DIR/model_save-58000.pt"
OPTIM_CHECKPOINT="$CKPT_DIR/model_save-optim-58000.pt"
CONFIG="$CKPT_DIR/config.yaml"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate osvi_mtlfd_fdemaio

export NUMBA_CUDA_USE_NVIDIA_BINDING=1
export CUDA_HOME="$ROOT/cuda117_toolkit"
export PYTHONPATH="$REPO:$FRAMEWORK/training:$FRAMEWORK/training/multi_task_il:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

cd "$REPO"

test -f "$CHECKPOINT"
test -f "$OPTIM_CHECKPOINT"
test -f "$CONFIG"

echo "===== OSVI-AWDA MULTITASK RESUME ====="
echo "Job ID: ${SLURM_JOB_ID:-local}"
echo "Node: $(hostname)"
echo "Checkpoint: $CHECKPOINT"
echo "Optimizer: $OPTIM_CHECKPOINT"
echo "Resume step: 58000"
echo "Save directory: $CKPT_DIR"

nvidia-smi

srun python -u mtlfd_adaptation/train_mtlfd.py \
    "$CHECKPOINT" \
    --resume \
    --workers 8 \
    --device 0

echo "===== TRAINING FINISHED ====="
