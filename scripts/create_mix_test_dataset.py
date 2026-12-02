#!/usr/bin/env python3
"""Create a read-only-in-practice offline robot test set with aligned task IDs.

Pick-place task_00..15 -> same IDs; nut task_00..08 -> task_16..24.
No source PKLs are modified. The destination is created only if absent.
"""
import argparse
import json
import os
import re
import shutil
from pathlib import Path

DATA = Path('/mnt/beegfs/f.demaio28/osvi_awda_finetune/data')
PICK = DATA / 'opt_dataset/pick_place/real_eye_in_hand_ur5e_pick_place'
NUT = DATA / 'nut_assembly_test/nut_assembly'
NUT_FALLBACK = DATA / 'nut_assembly_test'
OUTPUT = DATA / 'mix_dataset_test/agent'
TASK = re.compile(r'^task_(\d+)$')


def source_tasks(root):
    if not root.is_dir():
        raise FileNotFoundError(str(root))
    found = {}
    for child in sorted(root.iterdir()):
        m = TASK.fullmatch(child.name)
        if m and child.is_dir():
            task_id = int(m.group(1))
            if task_id in found:
                raise ValueError('Duplicate task ID {} in {}'.format(task_id, root))
            found[task_id] = child
    if not found:
        raise RuntimeError('No task_XX directories in {}'.format(root))
    return found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=('copy', 'symlink'), default='copy')
    ap.add_argument('--output', type=Path, default=OUTPUT)
    args = ap.parse_args()

    if args.output.exists() or args.output.is_symlink():
        raise FileExistsError('Output already exists; not overwriting: {}'.format(args.output))
    nut_root = NUT if NUT.is_dir() else NUT_FALLBACK
    groups = [('pick_place', PICK, source_tasks(PICK), 0, 0, 15),
              ('nut_assembly', nut_root, source_tasks(nut_root), 16, 0, 8)]
    entries = []
    for scenario, root, tasks, offset, lo, hi in groups:
        for old_id, source in sorted(tasks.items()):
            if not lo <= old_id <= hi:
                raise ValueError('Unexpected {} source task {} (expected {}..{})'.format(scenario, old_id, lo, hi))
            files = sorted(source.glob('traj*.pkl'))
            if not files:
                raise RuntimeError('No traj*.pkl in {}'.format(source))
            new_id = old_id + offset
            entries.append((scenario, old_id, new_id, source, files))
    ids = [e[2] for e in entries]
    if len(ids) != len(set(ids)):
        raise RuntimeError('Duplicate destination task IDs')
    if not set(range(16)).issubset(ids):
        print('WARNING: not all 16 pick-place tasks exist in source')
    if not any(e[0] == 'nut_assembly' for e in entries):
        raise RuntimeError('No nut assembly tasks')

    stage = args.output.with_name(args.output.name + '.building')
    if stage.exists() or stage.is_symlink():
        raise FileExistsError('Staging path exists: {}'.format(stage))
    stage.mkdir(parents=True)
    manifest = []
    try:
        for scenario, old_id, new_id, source, files in entries:
            destination = stage / 'task_{:02d}'.format(new_id)
            destination.mkdir()
            for src in files:
                dst = destination / src.name
                if args.mode == 'copy':
                    shutil.copy2(str(src), str(dst))
                else:
                    os.symlink(str(src.resolve()), str(dst))
            manifest.append(dict(scenario=scenario, source_task=old_id,
                                 test_task=new_id, source_dir=str(source),
                                 trajectories=len(files)))
            print('[{}] task_{:02d} -> task_{:02d}: {} PKL'.format(
                scenario, old_id, new_id, len(files)), flush=True)
        # Verify all entries and names before activating.
        for entry in manifest:
            d = stage / 'task_{:02d}'.format(entry['test_task'])
            if len(list(d.glob('traj*.pkl'))) != entry['trajectories']:
                raise RuntimeError('Copy/links missing in {}'.format(d))
        with open(str(stage / 'manifest.json'), 'w') as f:
            json.dump(manifest, f, indent=2)
        os.rename(str(stage), str(args.output))
    except Exception:
        print('Build failed; staging left at {} for inspection'.format(stage), flush=True)
        raise
    print('DONE: {} tasks in {}'.format(len(manifest), args.output), flush=True)


if __name__ == '__main__':
    main()
