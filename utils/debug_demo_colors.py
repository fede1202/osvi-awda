from pathlib import Path
import cv2
import numpy as np

from mtlfd_adaptation.trajectory_bridge import load_traj

ROOT = Path(
    "/mnt/beegfs/f.demaio28/osvi_awda_finetune/data/mix_dataset/demo"
)

OUT = Path(
    "/mnt/beegfs/f.demaio28/osvi_awda_finetune/debug_demo_colors"
)
OUT.mkdir(parents=True, exist_ok=True)

for task_id in [1, 17]:
    path = ROOT / f"task_{task_id:02d}" / "traj000.pkl"

    print("\nTASK:", task_id, flush=True)

    for is_real in [False, True]:
        traj, _ = load_traj(str(path), is_real=is_real)
        obs = traj.get(0)["obs"]
        image = np.asarray(obs["image"])

        print("is_real:", is_real)
        print("shape:", image.shape)
        print("dtype:", image.dtype)
        print("keys:", list(obs.keys()))

        # Save assuming the array is RGB.
        # cv2.imwrite expects BGR.
        rgb_file = OUT / (
            f"task_{task_id:02d}_isreal_{is_real}_as_RGB.png"
        )
        cv2.imwrite(
            str(rgb_file),
            cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        )

        # Save assuming the array is already BGR.
        bgr_file = OUT / (
            f"task_{task_id:02d}_isreal_{is_real}_as_BGR.png"
        )
        cv2.imwrite(str(bgr_file), image)

        print("Saved:", rgb_file.name, bgr_file.name)

print("\nDEBUG COMPLETATO:", OUT)
