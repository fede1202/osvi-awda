#!/usr/bin/env python3

from pathlib import Path
from collections import Counter
import numpy as np

from mtlfd_adaptation.trajectory_bridge import load_traj

ROOT = Path(
    "/mnt/beegfs/f.demaio28/osvi_awda_finetune/data/"
    "opt_dataset/pick_place/human_osvi_front_grasp_final"
)

total_files = 0
total_frames = 0
total_missing = 0
total_errors = 0

print("\n===== HUMAN OSVI ACTION VALIDATION =====", flush=True)

for task_id in range(16):

    task = "task_{:02d}".format(task_id)
    task_dir = ROOT / task

    files = sorted(task_dir.glob("traj*.pkl"))

    counts = Counter()
    counts["files"] = len(files)

    if len(files) != 40:
        print(
            "WARNING {}: expected 40 PKL, found {}".format(
                task, len(files)
            ),
            flush=True
        )
        counts["wrong_file_count"] = 1

    for path in files:

        try:
            traj, command = load_traj(str(path), is_real=True)

            n = len(traj)
            counts["frames"] += n

            for i in range(n):
                step = traj.get(i)

                # Il loader utilizza action a partire dal frame 1.
                if i == 0 and "action" not in step:
                    continue

                if "action" not in step:
                    counts["missing_action"] += 1
                    print(
                        "MISSING ACTION: {} frame {}".format(path, i),
                        flush=True
                    )
                    continue

                action = np.asarray(step["action"])

                if action.ndim != 1 or action.size == 0:
                    counts["invalid_action"] += 1
                    print(
                        "INVALID ACTION SHAPE: {} frame {} shape {}".format(
                            path, i, action.shape
                        ),
                        flush=True
                    )
                    continue

                try:
                    numeric = action.astype(np.float64)
                    if not np.isfinite(numeric).all():
                        raise ValueError("non-finite values")

                    gripper = numeric[-1]
                    _ = gripper > 0.01

                except (ValueError, TypeError, OverflowError) as exc:
                    counts["invalid_action"] += 1
                    print(
                        "INVALID ACTION: {} frame {} {}".format(
                            path, i, exc
                        ),
                        flush=True
                    )

        except Exception as exc:
            counts["load_errors"] += 1
            print(
                "LOAD ERROR: {} {}".format(path, exc),
                flush=True
            )

    print(
        "{}: {} PKL, {} frames, {} missing, {} invalid, {} errors".format(
            task,
            counts["files"],
            counts["frames"],
            counts["missing_action"],
            counts["invalid_action"],
            counts["load_errors"]
        ),
        flush=True
    )

    total_files += counts["files"]
    total_frames += counts["frames"]
    total_missing += counts["missing_action"]
    total_errors += (
        counts["load_errors"]
        + counts["invalid_action"]
        + counts["wrong_file_count"]
    )

print("\n========== FINAL SUMMARY ==========", flush=True)
print("Total PKL:", total_files)
print("Total frames:", total_frames)
print("Missing actions:", total_missing)
print("Other errors:", total_errors)

if total_files == 640 and total_missing == 0 and total_errors == 0:
    print("\nSUCCESS: ALL 640 PKL VALIDATED", flush=True)
else:
    print("\nWARNING: DATASET NOT FULLY VALIDATED", flush=True)
    raise SystemExit(1)
