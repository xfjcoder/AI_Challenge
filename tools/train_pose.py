#!/usr/bin/env python3
"""Train the coarse port / plug-tip keypoint detector (YOLO11n-pose) on CPU.

Uses every --train-step-th training frame (consecutive frames are near duplicates) and a
thinned validation set. No horizontal flips or rotations: the geometry is not symmetric
and the camera is fixed, so flipping would teach the model scenes it never sees.

usage (from the ws_aic pixi env):
  python tools/train_pose.py --data datasets/yolo_pose --out datasets/runs --name pose416
Resume an interrupted run with --resume.
"""

import argparse
import glob
import os

from ultralytics import YOLO


def write_list(paths, dest):
    with open(dest, "w") as f:
        f.write("\n".join(paths) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="pose416")
    ap.add_argument("--weights", default="aic_example_policies/aic_example_policies/ros/yolo11n.pt",
                    help="detection weights used to initialise the backbone")
    ap.add_argument("--imgsz", type=int, default=416)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--train-step", type=int, default=3)
    ap.add_argument("--val-step", type=int, default=5)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--finetune", help="start from these pose weights (low learning rate, short warmup)")
    a = ap.parse_args()

    data = os.path.abspath(a.data)
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    last = os.path.join(out, a.name, "weights", "last.pt")
    if a.resume:
        YOLO(last).train(resume=True)
        return

    train = sorted(glob.glob(os.path.join(data, "images", "train", "*.png")))[:: a.train_step]
    val = sorted(glob.glob(os.path.join(data, "images", "val", "*.png")))[:: a.val_step]
    write_list(train, os.path.join(data, "train_sub.txt"))
    write_list(val, os.path.join(data, "val_sub.txt"))
    with open(os.path.join(data, "data_train.yaml"), "w") as f:
        f.write(f"path: {data}\ntrain: train_sub.txt\nval: val_sub.txt\nkpt_shape: [2, 3]\nflip_idx: [0, 1]\n"
                "names:\n  0: sfp_port\n  1: sc_port\n  2: plug_tip\n")
    print(f"train {len(train)} frames, val {len(val)} frames")

    model = YOLO(a.finetune) if a.finetune else YOLO("yolo11n-pose.yaml").load(a.weights)
    extra = {"lr0": 0.002, "warmup_epochs": 0.5, "close_mosaic": 3} if a.finetune else {}
    model.train(
        data=os.path.join(data, "data_train.yaml"), epochs=a.epochs, imgsz=a.imgsz, batch=16, workers=8,
        device="cpu", amp=False, plots=False, patience=15, save_period=5, **{"close_mosaic": 10, **extra},
        fliplr=0.0, flipud=0.0, degrees=0.0, project=out, name=a.name, exist_ok=True,
    )


if __name__ == "__main__":
    main()
