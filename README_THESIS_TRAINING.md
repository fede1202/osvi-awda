# OSVI-AWDA — Thesis training experiments

This guide covers four experiments implemented in the OSVI-AWDA fork: fine-tuning on scripted robot trajectories, human-only Pick-and-Place, human-only Nut Assembly, and joint human-only training on both scenarios. All four use existing PKL datasets, the adapted data loader, and `mtlfd_adaptation/train_mtlfd.py`. The original `README.md` and `requirements.txt` remain unchanged.

## 1. Installation

Clone the unified branch once it has been published:

```bash
git clone --branch unified-training https://github.com/fede1202/osvi-awda.git
cd osvi-awda
```

All four original launchers activate `osvi_mtlfd_fdemaio`. The supplied `requirements_thesis_training.txt` reproduces the Python package pins from that environment (Linux x86_64, Python 3.7.16, PyTorch 1.13.0+cu117, torchvision 0.14.0+cu117, NumPy 1.21.5, Numba 0.55.1, cuda-python 11.7.1, pickle5 0.0.11). A local `certifi` reference has been replaced by its exported version. Install on a compatible CUDA-capable x86_64 system; these legacy wheels are not intended for ARM64/GB10.

```bash
conda create -n osvi_mtlfd_fdemaio python=3.7.16 pip=22.3.1 setuptools=65.6.3 wheel=0.38.4 -y
conda activate osvi_mtlfd_fdemaio
python -m pip install -r requirements_thesis_training.txt
python -m pip check
```

If legacy `gym==0.19.0` fails during wheel creation, retry after `python -m pip install 'wheel<0.38'`. This is a compatibility workaround, not a tested change to the original environment. Skip environment creation if the original working environment is already installed.

The Multi-Task-LFD-Training-Framework supplies the serialized trajectory class. Clone it as a sibling repository, or use an existing compatible checkout:

```bash
export REPO_ROOT="$PWD"
git clone https://github.com/fede1202/Multi-Task-LFD-Training-Framework.git ../Multi-Task-LFD-Training-Framework
git -C ../Multi-Task-LFD-Training-Framework checkout 4d253e0a9c24c4bb42f7102bf821b42a500942d6
export FRAMEWORK="$(cd ../Multi-Task-LFD-Training-Framework && pwd)"
export PYTHONPATH="$REPO_ROOT:$FRAMEWORK/training:$FRAMEWORK/training/multi_task_il:${PYTHONPATH:-}"
export CUDA_HOME=/absolute/path/to/cuda-11.7
export CUDA_PATH="$CUDA_HOME"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:$CUDA_HOME/lib:${LD_LIBRARY_PATH:-}"
export NUMBA_CUDA_USE_NVIDIA_BINDING=1
export PYTHONUNBUFFERED=1
```

Replace `CUDA_HOME` with the actual toolkit location (including NVVM/libdevice for CUDA Soft-DTW). The pinned LFD revision was supplied for preprocessing; its identity on the original training cluster has not been independently confirmed. Ensure pretrained torchvision ResNet-18 weights are available in the Torch cache if training without internet. Only load trusted PKLs and checkpoints.

On an allocated GPU node, verify the environment:

```bash
python - <<'PY'
import torch, torchvision, numpy, numba, cv2
from mtlfd_adaptation.trajectory_bridge import load_traj
from soft_dtw_cuda import SoftDTW
print(torch.__version__, torch.version.cuda, torchvision.__version__)
assert torch.cuda.is_available(), 'CUDA GPU required'
a = torch.randn(4, 20, 4, device='cuda', requires_grad=True)
b = torch.randn(4, 25, 4, device='cuda')
loss = SoftDTW(use_cuda=True, gamma=0.1)(a, b).mean()
loss.backward()
assert a.grad is not None and torch.isfinite(a.grad).all()
print('Soft-DTW OK:', loss.item())
PY
```

## 2. Experiment selection and checkpoints

All paths are relative to the repository root. Experiment YAMLs are stored in `mtlfd_adaptation/experiments/`.

| Experiment | SLURM launcher | YAML filename | Initial OSVI checkpoint |
|---|---|---|---|
| Scripted fine-tuning | `mtlfd_adaptation/train_mtlfd_finetune_real.sh` | `pick_place_mtlfd_finetune_real.yaml` | `model_save-70000.pt` |
| Human-only Pick-and-Place | `train_human_only.slurm` | `pick_place_human_only_heldout_0_5_10_15.yaml` | None |
| Human-only Nut Assembly | `mtlfd_adaptation/slurm_nut_assembly_training.sh` | `nut_assembly_human_only_heldout_0_4_8.yaml` | None |
| Human-only mixed training | `train_mix_dataset.slurm` | `mix_dataset_human_multitask.yaml` | None |

For scripted fine-tuning, supply the original compatible checkpoint, referenced by the historical wrapper as `pretrained/osvi_previous_training/model_save-70000.pt`. The wrapper does not establish its exact upstream run/configuration; provide the correct file separately and record its provenance. `--init-weights` loads only the model weights into a new training run, with a new optimizer and step counter. Do not use `--resume` to initialize a different experiment.

The three human-only experiments are independent fresh OSVI-AWDA training runs, not successive fine-tuning stages. They use a pretrained ResNet-18 visual backbone by default; no previous OSVI checkpoint is required.

## 3. Datasets

Organize the trajectories as follows (the root path is configurable):

```text
data/
├── opt_dataset/
│   └── pick_place/
│       ├── real_eye_in_hand_ur5e_pick_place/        # scripted robot trajectories
│       ├── human_osvi_front_grasp_final_pick_place/ # preprocessed human trajectories
│       └── human_rgb_pick_place/                   # human video context
├── nut_assembly/
│   ├── nut_assembly_agent/                         # preprocessed human trajectories
│   └── nut_assembly_demo/                          # human video context
└── mix_dataset/
    ├── agent/                                     # preprocessed human trajectories
    └── demo/                                      # human video context
```

Each stream contains `task_00/traj000.pkl`, `task_01/traj000.pkl`, etc. The current loader first searches `<root_dir>/<task_name>/<stream_name>_<task_name>/`, then falls back to `<root_dir>/<task_name>/<stream_name>/`. For example, `human_osvi_front_grasp_final` without `_pick_place` is also supported. The scripted YAML uses the folder name `real_eye_in_hand_ur5e_pick_place`; ensure that its contents are specifically the scripted trajectories used for fine-tuning, not a different robot dataset. A separate root can be used if needed.

| Experiment | `task_name` | `agent_name` | `demo_name` | `dataset.root_dir` |
|---|---|---|---|---|
| Scripted | `pick_place` | `real_eye_in_hand_ur5e` | `human_rgb` | `data/opt_dataset` |
| Human pick | `pick_place` | `human_osvi_front_grasp_final` | `human_rgb` | `data/opt_dataset` |
| Human nut | `nut_assembly` | `nut_assembly_agent` | `nut_assembly_demo` | `data` |
| Human mix | `mix_dataset` | `agent` | `demo` | `data` |

Generate the human-agent PKLs using the [human demonstration preprocessing pipeline](https://github.com/fede1202/hand_object_detector/tree/master/pipeline_preprocessing_human_data). The PKLs contain a `traj` object. Agent observations require a frontal image (`camera_front_image` or `front_camera_image`), `eef_pos` (XYZ in `base_link`, meters), and gripper commands in `action[-1]` for the relevant steps. Demo trajectories supply the video context. The real agent image resolution is 672 × 376 pixels. The loader pairs agent and demo trajectories within the same task and samples 10 context frames and 50 supervision points.

| Experiment | Train task IDs | Held-out IDs | Samples/task | Effective train batch |
|---|---|---|---:|---:|
| Scripted / Human pick | 1,2,3,4,6,7,8,9,11,12,13,14 | 0,5,10,15 | 2 | 24 |
| Human nut | 1,2,3,5,6,7 | 0,4,8 | 4 | 24 |
| Human mix | 1,2,3,4,6,7,8,9,11,12,13,14,17,18,19,21,22,23 | 0,5,10,15,16,20,24 | 2 | 36 |

The balanced sampler overrides the nominal `batch_size` when `samples_per_task` is enabled. Keep at least that many pairs per task. The validation loader uses the held-out IDs.

### Constructing the mixed human dataset

Preserve Pick-and-Place IDs 0–15 and map Nut Assembly IDs 0–8 to 16–24 in **both** streams. If the mixed dataset is not already available, the following example creates directory symlinks without modifying the source PKLs. Adjust the human pick path if the suffix-free directory is used.

```bash
export DATA_ROOT=/absolute/path/to/data
python - <<'PY'
import os
from pathlib import Path
root = Path(os.environ['DATA_ROOT']).resolve()
pick = root / 'opt_dataset/pick_place'
nut = root / 'nut_assembly'
out = root / 'mix_dataset'
assert not out.exists() and not out.is_symlink(), 'Mixed dataset already exists'
streams = {
    'agent': [(pick / 'human_osvi_front_grasp_final_pick_place', 0, 16),
              (nut / 'nut_assembly_agent', 16, 9)],
    'demo': [(pick / 'human_rgb_pick_place', 0, 16),
             (nut / 'nut_assembly_demo', 16, 9)],
}
links = []
for stream, groups in streams.items():
    for src, offset, count in groups:
        for task in range(count):
            folder = src / 'task_{:02d}'.format(task)
            assert folder.is_dir() and any(folder.glob('*.pkl')), str(folder)
            links.append((folder, out / stream / 'task_{:02d}'.format(task + offset)))
for source, dest in links:
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.symlink_to(source, target_is_directory=True)
print('Mixed human dataset:', out)
PY
```

This is a portable construction example, not a claim about the original dataset assembly procedure. `scripts/create_mix_test_dataset.py` builds a separate robot test dataset, not the human training dataset.

## 4. Launch training

### SLURM (original launchers)

From the repository root, create the log directory before submitting. Edit the hardcoded cluster paths, account, partition, environment and CUDA toolkit locations in each launcher as needed; also update the YAML's `dataset.root_dir`. The scripts may override shell environment variables. The original launchers point to the historical OSVI repository directory, so ensure they actually run the unified checkout.

```bash
mkdir -p mtlfd_adaptation/slurm_logs
export INIT_CKPT=/absolute/path/to/pretrained/osvi_previous_training/model_save-70000.pt
# Choose ONE experiment per submission:
sbatch mtlfd_adaptation/train_mtlfd_finetune_real.sh --init-weights "$INIT_CKPT"
sbatch train_human_only.slurm
sbatch mtlfd_adaptation/slurm_nut_assembly_training.sh
sbatch train_mix_dataset.slurm
```

The scripted `.sh` does **not** load initial weights automatically: pass `--init-weights` as shown. Its historical Python wrapper `mtlfd_adaptation/run_train_mtlfd_finetune_real.py` supplies the checkpoint and can resubmit jobs; it uses hardcoded paths and selects the newest matching run directory. The explicit `sbatch` command is preferable when starting a known run. All three human-only launchers omit `--init-weights` intentionally. For Human Pick, `RUN_MODE=smoke sbatch train_human_only.slurm` is a short training check; for Human Nut, use `sbatch mtlfd_adaptation/slurm_nut_assembly_smoke.sh`.

### Portable direct launch (on an allocated GPU)

Use the environment and exports from Section 1. Configure paths and create YAML copies to avoid modifying historical configurations:

```bash
export DATA_ROOT=/absolute/path/to/data
export PICK_ROOT="$DATA_ROOT/opt_dataset"
export SCRIPTED_ROOT="$PICK_ROOT"  # change if scripted data are stored separately
export OUTPUT_ROOT=/absolute/path/to/checkpoints
export INIT_CKPT=/absolute/path/to/pretrained/osvi_previous_training/model_save-70000.pt
mkdir -p "$OUTPUT_ROOT/configs"
python - <<'PY'
import os, yaml
from pathlib import Path
src = Path('mtlfd_adaptation/experiments')
out = Path(os.environ['OUTPUT_ROOT']) / 'configs'
for name, root in {
    'pick_place_mtlfd_finetune_real': 'SCRIPTED_ROOT',
    'pick_place_human_only_heldout_0_5_10_15': 'PICK_ROOT',
    'nut_assembly_human_only_heldout_0_4_8': 'DATA_ROOT',
    'mix_dataset_human_multitask': 'DATA_ROOT',
}.items():
    with (src / (name + '.yaml')).open() as f:
        cfg = yaml.safe_load(f)
    cfg['dataset']['root_dir'] = os.environ[root]
    with (out / (name + '.yaml')).open('w') as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
PY
run_train() {
    local name="$1"
    shift
    python -u mtlfd_adaptation/train_mtlfd.py \
        "$OUTPUT_ROOT/configs/$name.yaml" \
        --save-parent "$OUTPUT_ROOT" --device 0 --workers 8 --seed 0 "$@"
}
```

Choose one command below for each independent run:

```bash
# 1. Scripted fine-tuning
test -s "$INIT_CKPT" && run_train pick_place_mtlfd_finetune_real --init-weights "$INIT_CKPT"
```

```bash
# 2. Human-only Pick-and-Place
run_train pick_place_human_only_heldout_0_5_10_15
```

```bash
# 3. Human-only Nut Assembly
run_train nut_assembly_human_only_heldout_0_4_8
```

```bash
# 4. Human-only mixed training
run_train mix_dataset_human_multitask
```

## 5. Configuration, monitoring and resume

All four reference YAMLs use learning rate 0.0005, 10 context frames, image size 100 × 180 (height × width), `T_pair: 1`, latent dimension 60, image waypoints, grasp supervision and five base waypoints with sub-plans (15 concatenated predictions; the last five form the full plan).

| Parameter | Scripted | Human pick / nut / mix |
|---|---|---|
| Agent crop (top, bottom, left, right) | `[0,10,140,90]` | `[0,30,140,120]` |
| Demo crop | `[0,30,140,120]` | Same |
| Random crop / translate | `[12,16]` / `[12,16]` | Same |
| Color jitter | `[0.1,0.1,0.1]` | Same |
| Person recoloring / joystick removal | Disabled (default) | Enabled, agent training images only |
| Save frequency (steps) | 1000 | 1000 (pick/nut); 500 (mix) |

The human configurations use `person_aug_prob: 1.0`, source ROI `[207,63,314,102]`, and target ROI `[339,58,492,100]` for joystick removal. Adapt these ROIs and `mtlfd_adaptation/ur5e_zed_front_projection.yaml` when changing the workspace or camera; verify the projected positions. All four YAMLs set `batches: 3200000`; the trainer derives epochs from this budget rather than enforcing a guaranteed exact global step limit. The actual saved training stop step is not established by the YAML alone.

Before a long run, inspect a batch (repeat for each configuration, and check train/test colors, positions and grasp):

```bash
python utils/inspect_human_only_batch.py \
    --config "$OUTPUT_ROOT/configs/mix_dataset_human_multitask.yaml" \
    --output "$OUTPUT_ROOT/debug_mix" --num-workers 0 --mode train
```

Append `--debug-preprocessing-only` to a direct training command for diagnostic images without training. Verify a short forward/backward training run before full training.

The trainer saves `config.yaml`, `model_save-<step>.pt`, `model_save-optim-<step>.pt`, `log/` and `debug_images/` in `<output>/<experiment>/osvi_mtlfd_ckpt-<timestamp>/`. Monitor with:

```bash
tensorboard --logdir "$OUTPUT_ROOT" --port 6006
```

To continue any of the four runs, supply the saved config, model and optimizer from the same run and step:

```bash
export RUN_DIR=/absolute/path/to/osvi_mtlfd_ckpt-XXXXXXXXXX
export STEP=48000  # example; choose an existing step
test -s "$RUN_DIR/model_save-$STEP.pt" && \
    test -s "$RUN_DIR/model_save-optim-$STEP.pt" && \
    test -f "$RUN_DIR/config.yaml" && \
    python -u mtlfd_adaptation/train_mtlfd.py \
        "$RUN_DIR/model_save-$STEP.pt" --resume --device 0 --workers 8
```

Historical resume scripts (edit the hardcoded run paths before submitting):

| Experiment | Resume launcher | Checkpoint selection |
|---|---|---|
| Scripted | `mtlfd_adaptation/run_train_mtlfd_finetune_real.py` | Auto-resubmission; initial call starts a new job unless `--attach-job-id` is supplied. Prefer explicit resume above for a stopped run. |
| Human pick | `resume_human_only.slurm` | Latest model with corresponding optimizer in configured run |
| Human nut | `mtlfd_adaptation/slurm_nut_assembly_resume.sh` | Latest matching model/optimizer in `RUN_DIR` |
| Human mix | `resume_mix_dataset.slurm` | Hardcoded step 58000 and matching optimizer; update for another step/run |

Use `sbatch` for the `.slurm` and `.sh` resume scripts. Do not mix optimizer files from different runs. If data were relocated, review the saved config's root directory before resuming.

## 6. Integration and reproducibility notes

The integration is based on `nut_assembly_osvi` (`c4b23e0a0ef42b0e3b0fdff643fed0df4f14c2d3`), which already includes `human_training_osvi` (`2aa362a6e058b6fcf6d8f7199d94270b3c9a2e6d`) and the fine-tuning code. Merging `fdemaio-finetune` (`d5ca248a0e1f129ad5a6b2ac3b885529787382f9`) also preserves its separate documentation commit in history. Compared with the original fine-tune branch, the shared loader adds optional augmentations (off by default for scripted data), folder fallback and mixed-data color handling; the trajectory bridge adds pickle5 and NumPy compatibility. The model, trainer and fine-tuning YAML are unchanged by blob comparison.

Two compatibility checks are important before training on the unified branch:

- **Nut demo colors:** the latest loader uses `demo_is_real = task_id >= 16`. This distinguishes the mixed dataset streams but does not convert standalone Nut Assembly IDs 0–8. Inspect the actual frames. If they are BGR, an explicit standalone-nut color rule may be necessary. Such a change should be recorded and tested rather than silently applied to reproduce historical runs.
- **Grasp timing:** the loader associates the next observation's action (`elements[i+1]['action'][-1] > 0.01`) with the current position. This was designed for robot trajectories. Verify its alignment with human annotations, which are written on the corresponding frame. Retain the historical behavior unless deliberately testing a correction.

The requirements are based on the original environment export, not a newly tested installation. The export was obtained on a login node without `nvidia-smi` or `nvcc`; compute-node driver/toolkit, checkpoint provenance and exact cluster LFD revision require confirmation. Before a reproducible release, verify all four datasets/configs, CUDA Soft-DTW, a short training run and resume for each experiment. No code change or GPU validation is implied by this documentation.
