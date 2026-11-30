#!/usr/bin/env python3
"""Step through collected frames with the ground-truth port label drawn on them.

usage: view_labels.py <trial_dir>            e.g. datasets/collected/run_*/trial_03
       view_labels.py <trial_dir> --sheet out.png   (save a contact sheet instead of a window)

keys: d / right = next, a / left = previous, n = next trial dir, q / ESC = quit
Red cross = label (port frame origin projected into the camera); "OUT" = port not in view.
"""

import argparse
import glob
import json
import os

import cv2
import numpy as np


def render(png):
    d = json.load(open(png.replace(".png", ".json")))
    im = cv2.imread(png)
    if d.get("port_in_frame"):
        u, v = map(int, d["port_pixel"])
        cv2.circle(im, (u, v), 14, (0, 0, 255), 3)
        cv2.line(im, (u - 30, v), (u + 30, v), (0, 0, 255), 2)
        cv2.line(im, (u, v - 30), (u, v + 30), (0, 0, 255), 2)
    else:
        cv2.putText(im, "OUT", (20, 70), 0, 2.2, (0, 0, 255), 4)
    depth = d["port_in_cam"]["t"][2]
    cv2.putText(im, f"{os.path.basename(png)}  depth {depth:.3f} m", (20, im.shape[0] - 20), 0, 0.9, (0, 0, 0), 3)
    cv2.putText(im, f"{os.path.basename(png)}  depth {depth:.3f} m", (20, im.shape[0] - 20), 0, 0.9, (255, 255, 255), 1)
    return im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trial_dir")
    ap.add_argument("--sheet")
    a = ap.parse_args()
    frames = sorted(glob.glob(os.path.join(a.trial_dir, "frame_*.png")))
    if not frames:
        raise SystemExit(f"no frames in {a.trial_dir}")
    if a.sheet:
        pick = frames[:: max(1, len(frames) // 12)][:12]
        tiles = [cv2.resize(render(p), (384, 341)) for p in pick]
        rows = [np.hstack(tiles[i : i + 4]) for i in range(0, 12, 4) if len(tiles[i : i + 4]) == 4]
        cv2.imwrite(a.sheet, np.vstack(rows))
        print("wrote", a.sheet)
        return
    i = 0
    while True:
        cv2.imshow("labels", cv2.resize(render(frames[i]), (864, 768)))
        k = cv2.waitKey(0) & 0xFF
        if k in (ord("q"), 27):
            break
        if k in (ord("d"), 83):
            i = min(i + 1, len(frames) - 1)
        elif k in (ord("a"), 81):
            i = max(i - 1, 0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
