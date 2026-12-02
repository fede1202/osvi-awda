#!/usr/bin/env python3
"""Offline first-frame OSVI-AWDA inference for mixed pick-place and nut assembly.

Tasks 00..15 = pick-place; 16..24 = nut assembly (original nut ID = mixed ID - 16).
The checkpoint and config are the *multitask checkpoint's* files, while per-scenario
helpers retain the original offline tests' preprocessing and projection logic.
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import yaml

from hem.models.inverse_module import InverseImitation
from mtlfd_adaptation import debug_utils
import mtlfd_adaptation.mtlfd_dataset as dataset_module
from mtlfd_adaptation.mtlfd_dataset import MTLFDAgentTeacherDataset
from mtlfd_adaptation.trajectory_bridge import load_traj

DATA = Path('/mnt/beegfs/f.demaio28/osvi_awda_finetune/data')


def load_checkpoint(path, config, device):
    model = InverseImitation(**config['policy'])
    try:
        checkpoint = torch.load(str(path), map_location='cpu', weights_only=False)
    except TypeError:  # PyTorch version in the existing conda env
        checkpoint = torch.load(str(path), map_location='cpu')
    state = checkpoint.state_dict() if hasattr(checkpoint, 'state_dict') else checkpoint
    if isinstance(state, dict) and 'state_dict' in state:
        state = state['state_dict']
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def scenario_for_id(task_id):
    if 0 <= task_id <= 15:
        return 'pick_place', task_id
    if 16 <= task_id <= 24:
        return 'nut_assembly', task_id - 16
    raise ValueError('Unexpected mixed task ID: {}'.format(task_id))


def make_helper(cfg, scenario, original_ids):
    """Reuse the matching scenario's original offline dataset settings for GT/projection."""
    ds_cfg = dict(cfg['dataset'])
    ds_cfg.update(dict(
        train_tasks=sorted(original_ids), test_tasks=[],
        color_jitter=None, rand_translate=[0, 0], rand_flip=False,
        person_aug=False, joystick_aug=False, is_real=True,
    ))
    if scenario == 'pick_place':
        ds_cfg.update(dict(
            root_dir=str(DATA / 'opt_dataset'), task_name='pick_place',
            agent_name='real_eye_in_hand_ur5e', demo_name='human_rgb',
            rand_crop=None,
            # Preserve original pick-place offline crop from the experiment YAML.
        ))
    else:
        ds_cfg.update(dict(
            root_dir=str(DATA), task_name='nut_assembly',
            agent_name='nut_assembly_agent', demo_name='nut_assembly_demo',
            crop=[0, 10, 140, 90], demo_crop=[0, 30, 140, 120],
            rand_crop=[12, 16],
        ))
    return MTLFDAgentTeacherDataset(mode='train', **ds_cfg)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--robot-root', default=str(DATA / 'mix_dataset_test/agent'))
    parser.add_argument('--demo-root', default=str(DATA / 'mix_dataset/demo'))
    parser.add_argument('--output', required=True)
    parser.add_argument('--task-ids', type=int, nargs='*', default=None,
                        help='Mixed task IDs, e.g. 0 5 16 20 24')
    parser.add_argument('--max-files', type=int, default=0,
                        help='Max files overall; 0 means all')
    parser.add_argument('--max-files-per-task', type=int, default=0,
                        help='Max files for each task; 0 means all')
    parser.add_argument('--demo-index', type=int, default=0)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--dry-run', action='store_true',
                        help='Validate path mapping without GPU/model inference')
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    root = Path(args.robot_root)
    demo_root = Path(args.demo_root)
    if not root.is_dir() or not demo_root.is_dir():
        raise FileNotFoundError('Robot root or demo root not found: {}, {}'.format(root, demo_root))
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    selected = set(args.task_ids) if args.task_ids is not None else None
    task_entries = []
    for task_dir in sorted(root.glob('task_*')):
        if not task_dir.is_dir():
            continue
        task_id = int(task_dir.name.split('_')[-1])
        scenario, old_id = scenario_for_id(task_id)
        if selected is not None and task_id not in selected:
            continue
        files = sorted(task_dir.glob('traj*.pkl'))
        if args.max_files_per_task > 0:
            files = files[:args.max_files_per_task]
        demo_files = sorted((demo_root / task_dir.name).glob('traj*.pkl'))
        if files and not demo_files:
            raise FileNotFoundError('No demo PKL for {}'.format(task_dir.name))
        if files and args.demo_index >= len(demo_files):
            raise IndexError('demo-index {} exceeds {} demo files for {}'.format(
                args.demo_index, len(demo_files), task_dir.name))
        for robot in files:
            task_entries.append((task_id, scenario, old_id, robot,
                                 demo_files[args.demo_index]))

    if selected is not None:
        found = set(x[0] for x in task_entries)
        missing = selected - found
        if missing:
            raise RuntimeError('No robot PKLs for requested task IDs: {}'.format(sorted(missing)))
    if args.max_files > 0:
        task_entries = task_entries[:args.max_files]
    if not task_entries:
        raise RuntimeError('No robot trajectories found for this selection')

    print('Checkpoint:', args.checkpoint)
    print('Dataset test:', root)
    print('Human demos:', demo_root)
    print('Files selected:', len(task_entries))
    for t, scenario, old, robot, demo in task_entries:
        print('task_{:02d} ({}, source task_{:02d}) robot={} demo={}'.format(
            t, scenario, old, robot.name, demo.name), flush=True)
    if args.dry_run:
        print('DRY RUN OK (paths only; no PKLs loaded or model run)')
        return

    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable: use a GPU job')
    model = load_checkpoint(args.checkpoint, cfg, device)

    # Instantiate only needed scenario helpers. These reproduce the previous two
    # offline scripts' independent projection builders and preprocessing settings.
    helpers = {}
    for scenario in sorted(set(x[1] for x in task_entries)):
        old_ids = {x[2] for x in task_entries if x[1] == scenario}
        helpers[scenario] = make_helper(cfg, scenario, old_ids)

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    old_settle = dataset_module.AGENT_SETTLE_STEPS
    dataset_module.AGENT_SETTLE_STEPS = 0
    try:
        for i, (task_id, scenario, old_id, robot_path, demo_path) in enumerate(task_entries):
            ds = helpers[scenario]
            # Real robot images are BGR after OpenCV decode for both scenarios.
            robot_traj, _ = load_traj(str(robot_path), is_real=True)
            # Verified channel-order behavior on the human demos:
            # pick-place is already RGB; nut demo needs BGR->RGB.
            demo_traj, _ = load_traj(str(demo_path), is_real=(scenario == 'nut_assembly'))
            context = ds._make_context(demo_traj)
            agent = ds._make_agent_sample(robot_traj)
            if agent['images'].shape[0] < 2:
                raise RuntimeError('Expected >=2 robot conditioning frames')
            # Identical to earlier offline tests: use raw frame 0 twice.
            agent['images'][1:] = agent['images'][0:1]
            ctx = torch.from_numpy(context['video'][None]).to(device)
            images = torch.from_numpy(agent['images'][None]).to(device)
            states = torch.from_numpy(agent['states'][None]).to(device)
            ents = torch.tensor([int(agent['head_label'])], dtype=torch.long, device=device)
            with torch.no_grad():
                prediction = model(states, images, ctx, ret_dist=False, ents=ents)
            pred = prediction['waypoints'][0, -5:].detach().cpu().numpy()
            gt = agent['traj_points']
            projection = agent['projection_matrix']
            sample_dir = out / ('task_{:02d}_{}'.format(task_id, robot_path.stem))
            sample_dir.mkdir(parents=True, exist_ok=True)
            overlay = sample_dir / 'waypoints.png'
            debug_utils.save_waypoint_overlay(
                str(overlay), agent['images'][0], pred, gt, projection,
                image_waypoints=cfg.get('image_waypoints', False))
            debug_utils.save_frame_grid(context['video'], str(sample_dir / 'demo_context.png'))
            debug_utils.save_frame_grid(agent['images'], str(sample_dir / 'agent_frames.png'))
            np.savetxt(str(sample_dir / 'pred_waypoints.csv'), pred, delimiter=',')
            np.savetxt(str(sample_dir / 'gt_traj_points.csv'), gt, delimiter=',')
            np.savetxt(str(sample_dir / 'projection_matrix.csv'), projection, delimiter=',')
            rows.append(dict(task='task_{:02d}'.format(task_id), scenario=scenario,
                             original_task='task_{:02d}'.format(old_id),
                             robot_pkl=str(robot_path), demo_pkl=str(demo_path),
                             overlay=str(overlay)))
            print('[{}/{}] {}'.format(i + 1, len(task_entries), overlay), flush=True)
    finally:
        dataset_module.AGENT_SETTLE_STEPS = old_settle
    with open(str(out / 'summary.json'), 'w') as f:
        json.dump(rows, f, indent=2)
    print('DONE: {} overlays'.format(len(rows)), flush=True)


if __name__ == '__main__':
    main()
