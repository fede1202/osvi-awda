#!/bin/bash
#SBATCH -A did_robot_learning_359
#SBATCH --partition=gpuq
#SBATCH --exclude=gnode09,gnode14
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=07:00:00
#SBATCH --job-name=osvi_mix_train
#SBATCH --output=mtlfd_adaptation/slurm_logs/mix_training_%j.out
#SBATCH --export=ALL

set -euo pipefail

ROOT="/mnt/beegfs/f.demaio28/osvi_awda_finetune"
REPO="$ROOT/repos/osvi-awda"
FRAMEWORK="$ROOT/repos/Multi-Task-LFD-Training-Framework"

CONFIG="mtlfd_adaptation/experiments/mix_dataset_human_multitask.yaml"
SAVE_PARENT="$ROOT/checkpoints/mix_dataset_human_training"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate osvi_mtlfd_fdemaio

export NUMBA_CUDA_USE_NVIDIA_BINDING=1
export CUDA_HOME="$ROOT/cuda117_toolkit"

export PYTHONPATH="$REPO:$FRAMEWORK/training:$FRAMEWORK/training/multi_task_il:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

cd "$REPO"

echo "===== OSVI-AWDA HUMAN MULTITASK TRAINING ====="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "Config: $CONFIG"
echo "Checkpoints: $SAVE_PARENT"

nvidia-smi

python - "$CONFIG" <<'PY'
import sys
import yaml

with open(sys.argv[1]) as f:
    cfg = yaml.safe_load(f)

tasks = cfg["dataset"]["train_tasks"]
samples = cfg["samples_per_task"]

assert len(tasks) == 18
assert len(set(tasks)) == 18
assert samples == 2
assert cfg["batch_size"] == 36
assert len(tasks) * samples == cfg["batch_size"]

print("Multitask configuration verified!")
print("Training tasks:", tasks)
print("Samples per task:", samples)
print("Batch size:", cfg["batch_size"])
PY

mkdir -p "$SAVE_PARENT"

srun python -u mtlfd_adaptation/train_mtlfd.py \
    "$CONFIG" \
    --save-parent "$SAVE_PARENT" \
    --workers 8 \
    --device 0

echo "Training completed."
