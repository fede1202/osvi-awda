#!/bin/bash
#SBATCH -A did_robot_learning_359
#SBATCH --partition=gpuq
#SBATCH --exclude=gnode09
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:30:00
#SBATCH --job-name=osvi_mix_batch
#SBATCH --output=mtlfd_adaptation/slurm_logs/mix_batch_%j.out
#SBATCH --export=ALL

set -euo pipefail

REPO="/mnt/beegfs/f.demaio28/osvi_awda_finetune/repos/osvi-awda"
CONFIG="$REPO/mtlfd_adaptation/experiments/mix_dataset_human_multitask.yaml"
SCRIPT="$REPO/utils/inspect_human_only_batch.py"
OUTPUT="/mnt/beegfs/f.demaio28/osvi_awda_finetune/offline_debug_mix_dataset_batch"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate osvi_mtlfd_fdemaio

export NUMBA_CUDA_USE_NVIDIA_BINDING=1
export CUDA_HOME="/mnt/beegfs/f.demaio28/osvi_awda_finetune/cuda117_toolkit"

cd "$REPO"

FRAMEWORK="/mnt/beegfs/f.demaio28/osvi_awda_finetune/repos/Multi-Task-LFD-Training-Framework"
export PYTHONPATH="$REPO:$FRAMEWORK/training:$FRAMEWORK/training/multi_task_il:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

echo "===== OSVI-AWDA MULTITASK BATCH INSPECTION ====="
echo "Job ID: ${SLURM_JOB_ID:-local}"
echo "Node: $(hostname)"
echo "Config: $CONFIG"

# Check configuration
python - "$CONFIG" <<'PY'
import sys
import yaml

with open(sys.argv[1]) as f:
    cfg = yaml.safe_load(f)

tasks = cfg["dataset"]["train_tasks"]
spt = cfg["samples_per_task"]
effective = len(tasks) * spt

print("Training tasks:", tasks)
print("Samples per task:", spt)
print("Effective batch size:", effective)

assert len(tasks) == 18
assert len(set(tasks)) == 18
assert spt == 2
assert cfg["batch_size"] == 36
assert effective == 36

print("Configuration verified!")
PY

mkdir -p "$OUTPUT"

# Generate exactly one batch. No training.
srun python -u "$SCRIPT" \
    --config "$CONFIG" \
    --output "$OUTPUT" \
    --mode train \
    --batch-size 36 \
    --num-workers 0 \
    --seed 42

echo "Batch inspection completed!"
echo "Results: $OUTPUT"
