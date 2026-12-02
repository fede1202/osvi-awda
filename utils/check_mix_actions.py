#!/usr/bin/env python3

from pathlib import Path
from collections import Counter
import pickle

ROOT = Path(
    "/mnt/beegfs/f.demaio28/osvi_awda_finetune/data/mix_dataset/agent"
)

counts = Counter()

for task_dir in sorted(ROOT.glob("task_*")):
    if not task_dir.is_dir():
        continue

    pkl_files = sorted(task_dir.rglob("*.pkl"))
    missing = []
    unknown = []
    failed = []

    for path in pkl_files:
        try:
            with open(path, "rb") as f:
                data = pickle.load(f)

            if isinstance(data, (list, tuple)):
                elements = data
            elif isinstance(data, dict):
                elements = next(
                    (
                        data[k]
                        for k in ("traj", "trajectory", "steps")
                        if k in data
                    ),
                    None,
                )
            else:
                elements = None

            if not isinstance(elements, (list, tuple)):
                unknown.append(path.name)
                continue

            absent = [
                i for i, step in enumerate(elements)
                if not isinstance(step, dict) or "action" not in step
            ]

            if absent:
                missing.append((path.name, len(absent), absent[:5]))

        except Exception as exc:
            failed.append((path.name, str(exc)))

    counts["total"] += len(pkl_files)
    counts["missing"] += len(missing)
    counts["unknown"] += len(unknown)
    counts["failed"] += len(failed)

    print(f"\n{task_dir.name}: {len(pkl_files)} PKL")
    print(f"  Missing action: {len(missing)}")
    print(f"  Unknown format: {len(unknown)}")
    print(f"  Load errors: {len(failed)}")

    for item in missing[:5]:
        print("  MISSING:", item)

    for name in unknown[:5]:
        print("  UNKNOWN:", name)

    for item in failed[:5]:
        print("  ERROR:", item)

print("\nTOTAL:", dict(counts))
