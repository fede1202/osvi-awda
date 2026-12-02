# OSVI-AWDA — Fine-tuning on scripted trajectories

This guide describes the real-world Pick-and-Place fine-tuning workflow in the [`fdemaio-finetune`](https://github.com/fede1202/osvi-awda/tree/fdemaio-finetune) branch of OSVI-AWDA. It uses human demonstration videos as task context and scripted UR5e trajectories as agent supervision. It assumes the trajectories have already been collected and saved as PKL files; it does not generate scripted trajectories or execute a physical robot.

## 1. Installation

### Clone the repositories

```bash
mkdir -p ~/osvi_finetune
cd ~/osvi_finetune

git clone --branch fdemaio-finetune https://github.com/fede1202/osvi-awda.git
git clone https://github.com/fede1202/Multi-Task-LFD-Training-Framework.git

cd Multi-Task-LFD-Training-Framework
git checkout 4d253e0a9c24c4bb42f7102bf821b42a500942d6
cd ../osvi-awda
git checkout 227e7fd9e57dfaeb24e5036d96d81c3626933e91
export REPO_ROOT="$PWD"
export PYTHONPATH="$REPO_ROOT:$REPO_ROOT/../Multi-Task-LFD-Training-Framework/training:${PYTHONPATH:-}"
```

The LFD repository provides `multi_task_il.datasets.savers.Trajectory`, needed to deserialize PKLs. The LFD revision above is the revision supplied for the human preprocessing release; its use in the original scripted fine-tuning run still needs confirmation. Only load trusted PKLs and checkpoints.

### Python and CUDA environment

The exported `osvi_mtlfd_fdemaio` environment uses Ubuntu 24.04.1 LTS (Linux x86-64 login node), Python 3.7.16, PyTorch 1.13.0+cu117, torchvision 0.14.0+cu117, CUDA 11.7 (PyTorch build), Numba 0.55.1, llvmlite 0.38.1, cuda-python 11.7.1, NumPy 1.21.5 and pickle5 0.0.11. The login-node export did not have `nvidia-smi` or `nvcc` available; GPU model, driver and toolkit compiler version on the training node are not confirmed.

Create the environment on Linux x86-64 with the exported Python and packaging-tool versions. From the repository root, install the accompanying `requirements_finetune.txt` instead of the upstream simulation-oriented `requirements.txt`:

```bash
conda create -n osvi_mtlfd_fdemaio python=3.7.16 pip=22.3.1 setuptools=65.6.3 wheel=0.38.4 -y
conda activate osvi_mtlfd_fdemaio
python -m pip install -r requirements_finetune.txt
python -m pip check
```

The requirements file retains the exported pip versions, replaces the machine-local certifi URL with `certifi==2022.12.7`, and explicitly pins the CUDA 11.7 PyTorch/torchvision wheel builds reported at runtime. It includes the official PyTorch CUDA 11.7 wheel index. If that index cannot be reached, obtain the corresponding trusted wheels separately. This recipe is derived from the export, not tested as a fresh installation. Python 3.7 is end-of-life; use this isolated legacy environment for reproduction only. The requirements are intended for the real-data training path, not all simulation/evaluation tools.

Use a compatible NVIDIA driver and CUDA 11.7 toolkit (including NVVM and libdevice). Set the toolkit path to your actual installation, not the cluster-specific path in the launcher:

```bash
export CUDA_HOME=/usr/local/cuda-11.7
export CUDA_PATH="$CUDA_HOME"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:$CUDA_HOME/lib:${LD_LIBRARY_PATH:-}"
export NUMBA_CUDA_USE_NVIDIA_BINDING=1
```

Test CUDA and the Soft-DTW kernel before starting training. Older Numba versions can fail with newer NVIDIA driver bindings or NVVM versions. The baseline setup script documents a workaround for a different environment; do not apply its dependency changes to this exported environment unless troubleshooting requires it. do not assume the CUDA version reported by `nvidia-smi` is the installed toolkit.

```bash
python - <<'PY'
import torch, torchvision, cv2, numpy, numba
from mtlfd_adaptation.trajectory_bridge import load_traj
from soft_dtw_cuda import SoftDTW
print(torch.__version__, torch.version.cuda, torch.cuda.is_available())
assert torch.cuda.is_available(), 'CUDA GPU required'
a = torch.randn(4, 20, 4, device='cuda', requires_grad=True)
b = torch.randn(4, 25, 4, device='cuda')
loss = SoftDTW(use_cuda=True, gamma=0.1)(a, b).mean()
loss.backward()
print('Soft-DTW OK:', loss.item(), 'gradient:', a.grad is not None)
PY
```

Run the CUDA/Soft-DTW test on a GPU compute node (not the login node). New GPU architectures, including ARM64/GB10, may require a different software stack; these pins are for the exported x86-64 environment.

## 2. Dataset and initial checkpoint

Arrange the dataset as follows (the directory names must match the configuration):

```text
opt_dataset/
└── pick_place/
    ├── real_eye_in_hand_ur5e_pick_place/   # scripted agent trajectories for this run
    │   ├── task_00/traj000.pkl
    │   ├── task_01/traj000.pkl
    │   └── ... task_15/
    └── human_rgb_pick_place/             # human demonstration videos
        ├── task_00/traj000.pkl
        ├── task_01/traj000.pkl
        └── ... task_15/
```

The scripted dataset must be placed under the configured agent directory or `dataset.agent_name` must be changed to its actual prefix. The loader does not distinguish scripted and recorded robot data by filename; do not accidentally point the configuration at a different dataset with the same directory name. Each configured train and held-out task must have PKLs in both streams. With balanced sampling, each task must have at least `samples_per_task` agent/demo pairs.

- PKLs contain a dictionary with `traj` (a compatible LFD `Trajectory`). The agent trajectory provides front-camera RGB frames, `obs['eef_pos']` (absolute XYZ in `base_link`, meters), and `action[-1]` (gripper command). The loader treats values above 0.01 as closed and uses the next step's action to label the current position. The demo stream needs only front-camera images.
- `camera_front_image` (or `front_camera_image`) is aliased to `obs['image']`. With `is_real: true`, the agent's BGR images are converted to RGB when the alias is created. The human demo stream is not flipped by this branch; verify it is already RGB. Images already under `obs['image']` are not converted.
- The expected real agent canvas is 672 × 376 pixels. Agent and demo PKLs are paired by task ID, not by trajectory number: the loader enumerates the Cartesian product of trajectories within each task.
- The loader resamples the complete agent path to 50 points for supervision and uses 10 sampled human context frames. With `T_pair: 1`, the agent input contains two consecutive frames, starting at raw frame 1 in waypoint mode (clamped for short trajectories).

The original fine-tuning wrapper points to `pretrained/osvi_previous_training/model_save-70000.pt`. Obtain the compatible **previous-training checkpoint** separately and place it at a known path. The checkpoint must match the model architecture in the YAML; a checkpoint with the same filename but from another experiment is not necessarily equivalent. The repository launcher references the file but does not supply a download URL.

## 3. Configure and run fine-tuning

All commands below are run from the root of `osvi-awda`, with the environment activated. Set absolute paths for your data, checkpoint and output folder:

```bash
export EXPERT_DATA=/absolute/path/to/opt_dataset
export INIT_WEIGHTS=/absolute/path/to/model_save-70000.pt
export SAVE_PATH="$REPO_ROOT/outputs/osvi_mtlfd"
export CUDA_VISIBLE_DEVICES=0
mkdir -p "$SAVE_PATH/configs"
```

The original configuration contains a hardcoded cluster dataset path. `EXPERT_DATA` alone does not override it. Make a portable copy of the exact experiment YAML (keeping the original file unchanged):

```bash
export CONFIG="$SAVE_PATH/configs/pick_place_mtlfd_finetune_real.yaml"
python - <<'PY'
import os, yaml
src = 'mtlfd_adaptation/experiments/pick_place_mtlfd_finetune_real.yaml'
with open(src) as f:
    cfg = yaml.safe_load(f)
cfg['dataset']['root_dir'] = os.environ['EXPERT_DATA']
# If your scripted trajectories have a different folder prefix, set agent_name here.
with open(os.environ['CONFIG'], 'w') as f:
    yaml.safe_dump(cfg, f, sort_keys=False)
PY
```

### Optional: check data preprocessing before training

```bash
python -u mtlfd_adaptation/train_mtlfd.py "$CONFIG" \
  --save-parent "$SAVE_PATH" --device 0 --workers 2 \
  --debug-preprocessing-only
```

This produces sample preprocessing images in a timestamped output folder and exits before model initialization/training. Inspect both agent and demo images (color order, crops, scene alignment) before proceeding. The check creates a run directory, so use the full path of the actual training run when resuming later.

### Start fine-tuning

```bash
python -u mtlfd_adaptation/train_mtlfd.py "$CONFIG" \
  --save-parent "$SAVE_PATH" \
  --device 0 --workers 8 --seed 0 \
  --init-weights "$INIT_WEIGHTS"
```

`--init-weights` loads only the model weights into a new run, with a fresh optimizer and step counter. It does **not** continue the previous run's optimizer or counter. Without either `--init-weights` or `--resume`, the entrypoint does not load the previous OSVI-AWDA checkpoint. Model construction may download pretrained ResNet weights if they are not cached.

### SLURM (optional)

The repository also includes `mtlfd_adaptation/train_mtlfd_finetune_real.sh` and `mtlfd_adaptation/run_train_mtlfd_finetune_real.py`. They contain machine-specific paths, SLURM account/QoS/partition and CUDA settings; update them before use on another cluster. The shell launcher forwards `--init-weights` to the Python entrypoint; it does not set that checkpoint by itself. After editing the paths (including `EXPERT_DATA`, `PYTHONPATH` and `CUDA117_PREFIX`), create `mtlfd_adaptation/slurm_logs` before submitting:

```bash
mkdir -p mtlfd_adaptation/slurm_logs
EXPERIMENT_FILE="$CONFIG" SAVE_PATH="$SAVE_PATH" \
  sbatch mtlfd_adaptation/train_mtlfd_finetune_real.sh --init-weights "$INIT_WEIGHTS"
```

The Python wrapper can automatically resubmit jobs using `--resume`; its `REPO_ROOT`, `EXPERIMENT_YAML`, `SAVE_PARENT` and `INIT_WEIGHTS` are hardcoded. Prefer the explicit commands above when reusing the code. If using the wrapper, select a dedicated output parent and note that it picks the most recently created matching checkpoint directory, which can include a preprocessing-only run.

## 4. Main configurable parameters

Edit the portable YAML copy, not the original experiment. The following values come from `pick_place_mtlfd_finetune_real.yaml`; they are not a recovered saved configuration from a specific training run.

| YAML key | Reference value | Meaning |
|---|---|---|
| `dataset.root_dir` | local absolute path | Parent of `pick_place/` |
| `dataset.task_name` | `pick_place` | Dataset task family |
| `dataset.agent_name` | `real_eye_in_hand_ur5e` | Agent folder prefix |
| `dataset.demo_name` | `human_rgb` | Human demo folder prefix |
| `dataset.train_tasks` | `[1,2,3,4,6,7,8,9,11,12,13,14]` | Training task IDs |
| `dataset.test_tasks` | `[0,5,10,15]` | Held-out IDs, used by the validation loader |
| `dataset.traj_per_task`, `dataset.demo_per_task` | unset | Optional cap on sorted PKLs per task and stream |
| `dataset.is_real` | `true` | Real-camera projection and real position fields |
| `dataset.T_context` | `10` | Human context frames |
| `dataset.T_pair`, `dataset.agent_context` | `1`, `0` | Agent observation window; `agent_context` is stored but not used to construct extra frames in this branch |
| `dataset.height`, `dataset.width` | `100`, `180` | Network input dimensions |
| `dataset.crop` | `[0,10,140,90]` | Agent crop (top, bottom, left, right pixels removed) |
| `dataset.demo_crop` | `[0,30,140,120]` | Demo crop (same convention) |
| `dataset.rand_crop`, `dataset.rand_translate` | `[12,16]`, `[12,16]` | Spatial augmentation |
| `dataset.color_jitter` | `[0.1,0.1,0.1]` | Color augmentation |
| `dataset.rand_flip`, `dataset.flip_sync` | `false`, `true` | Random flipping and synchronization |
| `dataset.sample_sides` | `true` | Include first and last human demo frames |
| `lr` | `0.0005` | Learning rate |
| `samples_per_task` | `2` | Balanced samples per task in each batch |
| `batch_size` | `30` | Used only when balanced sampling is disabled |
| `batches`, `epochs` | `3200000`, `2000` | Training schedule; positive `batches` determines the calculated epoch count |
| `loader_workers` | `10` | Data-loader workers (CLI `--workers` overrides) |
| `save_freq`, `save_optim` | `1000`, `true` | Checkpoint interval and optimizer saving |
| `log_freq`, `img_log_freq` | `20`, `500` | Logging intervals; image interval must be divisible by log interval |
| `mixup` | `true` | Training mixup configuration |
| `image_waypoints` | `true` | Image-coordinate waypoints with calibrated projection |
| `policy.waypoints`, `policy.sub_waypoints`, `policy.grasp` | `5`, `true`, `true` | Waypoint architecture and grasp attribute |

With `samples_per_task: 2`, the effective batch size is **24 for training** (12 tasks × 2) and **8 for validation** (4 tasks × 2), assuming sufficient pairs. The `batch_size: 30` field is ignored by the balanced sampler. Do not change architecture parameters arbitrarily when warm-starting: strict state-dict loading requires compatible weights.

For a different camera, update `mtlfd_adaptation/ur5e_zed_front_projection.yaml` (resolution and calibrated projection matrix) and adjust the agent/demo crops. The real-camera projection is expressed in `base_link` and must match the agent XYZ labels. The loader incorporates the crop and spatial augmentations into the sample projection. Check color ordering, coordinate units, gripper labels and task IDs on any new dataset before training.

## 5. Outputs and resume

Training writes to:

```text
outputs/osvi_mtlfd/pick_place_mtlfd_finetune_real/osvi_mtlfd_ckpt-<timestamp>/
├── config.yaml
├── model_save-1000.pt
├── model_save-optim-1000.pt
├── ...
├── log/                    # TensorBoard
└── debug_images/           # preprocessing and predicted vs. target overlays
```

To monitor training:

```bash
tensorboard --logdir "$SAVE_PATH"
```

Resume from a specific checkpoint of **the same fine-tuning run**, with its matching `config.yaml` and optimizer file in the same folder:

```bash
export RUN_DIR=/absolute/path/to/osvi_mtlfd_ckpt-TIMESTAMP
python -u mtlfd_adaptation/train_mtlfd.py "$RUN_DIR/model_save-1000.pt" \
  --resume --device 0 --workers 8 --seed 0
```

Replace `1000` with the actual checkpoint step. Do not pass `--init-weights` for a resume. A resume restores the model, optimizer and step counter; it is not an exact replay of all random sampler/scheduler state. The trainer calculates an epoch count from `batches` but does not enforce a strict step stop within the loop; a resumed job may run beyond the nominal step budget. Select the desired checkpoint explicitly. The wrapper checks its target only between SLURM jobs.

The `sub_waypoints: true` configuration produces 15 attributed waypoints arranged in sub-plans of lengths 1–5. The final block of five is the deployable plan; it is not a continuous 15-waypoint trajectory. The debug visualization already selects the final block. These outputs are for model training and offline inspection; real robot deployment requires the separate controller and appropriate safety/calibration checks.

## Reproducibility notes

Code inspected: OSVI-AWDA commit `227e7fd9e57dfaeb24e5036d96d81c3626933e91`. The checked-in launcher/configuration establish the intended warm-start procedure, but the original dataset, checkpoint contents, and final saved experiment config have not been independently verified. The software versions are now documented from the supplied environment export, but a clean installation and GPU-node execution have not been tested. For exact experimental reproduction, publish the dataset/checkpoint locations (and preferably checksums) and the saved run `config.yaml`. Record the GPU model, driver and CUDA toolkit version on the compute node.

Original OSVI-AWDA paper: [One-shot Visual Imitation via Attributed Waypoints and Demonstration Augmentation](https://arxiv.org/abs/2302.04856). See the repository's [README](README.md) for the original simulated training and evaluation workflow.
