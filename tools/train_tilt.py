#!/usr/bin/env python3
"""Plug tilt regressor from home-view crops (data: GraspCapturePolicy, datasets/grasp_cap).
Label: plug rotation error in the tcp frame (rotvec, deg) vs the nominal plug-in-tcp rotation, per grasp.
Grouped K-fold over grasps; prints RMSE per axis against the predict-the-mean baseline.
usage: train_tilt.py --type sc|sfp [--epochs 60] [--folds 5]"""
import argparse, glob, json, os, sys
import cv2, numpy as np, torch, torch.nn as nn
from scipy.spatial.transform import Rotation as R
sys.path.insert(0, "aic_example_policies/aic_example_policies/ros")
import vision_geometry as vg
from transforms3d.quaternions import quat2mat

FX, CX, CY = vg.FX, vg.CX, vg.CY
HALF = 112  # crop half size in px (224 -> 112 after resize)

def mat(d): return vg.transform(d["t"], d["q_wxyz"])

def build(typ, root, cache):
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=True); return z["X"], z["Y"], z["G"]
    Rn = quat2mat(vg.CONST[typ]["tip_in_tcp_q_wxyz"])
    X, Y, G = [], [], []
    for gi, tj in enumerate(sorted(glob.glob(f"{root}/*/trial_*/trial.json"))):
        if json.load(open(tj)).get("plug_type") != typ: continue
        d = os.path.dirname(tj)
        fr = sorted(glob.glob(d + "/frame_?????.json"))[12::3][:14]
        labs, crops = [], []
        for fj in fr:
            f = json.load(open(fj))
            try:
                tip_cam = mat(f["tip_in_cam"]); tip = mat(f["cam_in_base"]) @ tip_cam; tcp = mat(f["tcp_in_base"])
            except Exception: continue
            labs.append(R.from_matrix(tcp[:3, :3].T @ tip[:3, :3] @ Rn.T).as_rotvec())
            p = tip_cam[:3, 3]; u, v = FX * p[0] / p[2] + CX, FX * p[1] / p[2] + CY
            im = cv2.imread(fj.replace(".json", ".png"))
            u, v = int(round(u)), int(round(v))
            pad = cv2.copyMakeBorder(im, 2 * HALF, 2 * HALF, 2 * HALF, 2 * HALF, cv2.BORDER_REPLICATE)
            crops.append(pad[v + 2 * HALF - HALF - 16: v + 2 * HALF + HALF + 16, u + 2 * HALF - HALF - 16: u + 2 * HALF + HALF + 16])
        if len(labs) < 4: continue
        y = np.degrees(np.median(labs, axis=0))
        for c in crops: X.append(c); Y.append(y); G.append(gi)
    X, Y, G = np.array(X), np.array(Y, dtype=np.float32), np.array(G)
    np.savez(cache, X=X, Y=Y, G=G); return X, Y, G

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        def blk(i, o): return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))
        self.f = nn.Sequential(blk(3, 16), blk(16, 32), blk(32, 64), blk(64, 96), blk(96, 128), nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.h = nn.Sequential(nn.Dropout(0.3), nn.Linear(128, 3))
    def forward(self, x): return self.h(self.f(x))

def prep(xb, train):
    n = len(xb)
    out = np.empty((n, 224, 224, 3), np.uint8)
    for i in range(n):
        ox, oy = (np.random.randint(0, 33, 2) if train else (16, 16))
        out[i] = xb[i][oy:oy + 224, ox:ox + 224]
    t = torch.from_numpy(out).permute(0, 3, 1, 2).float() / 255.0
    if train: t = t * (1 + 0.1 * (torch.rand(n, 1, 1, 1) - 0.5)) + 0.05 * (torch.rand(n, 1, 1, 1) - 0.5)
    return nn.functional.interpolate(t, size=112, mode="area")

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--type", default="sc"); ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--folds", type=int, default=5); ap.add_argument("--root", default="datasets/grasp_cap"); a = ap.parse_args()
    X, Y, G = build(a.type, a.root, f"datasets/runs/tilt_crops_{a.type}.npz")
    ug = np.unique(G); print(len(ug), "grasps,", len(X), "crops; label std", Y.std(0).round(2))
    rng = np.random.RandomState(0); perm = rng.permutation(ug); folds = np.array_split(perm, a.folds)
    err, base = [], []
    torch.set_num_threads(8)
    for k, te_g in enumerate(folds):
        te = np.isin(G, te_g); tr = ~te
        mu, sd = Y[tr].mean(0), Y[tr].std(0) + 1e-6
        net = Net(); opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-3)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=int(a.epochs * (tr.sum() // 32 + 1)))
        idx = np.where(tr)[0]
        for ep in range(a.epochs):
            net.train(); np.random.shuffle(idx)
            for b in range(0, len(idx), 32):
                bi = idx[b:b + 32]
                loss = nn.functional.smooth_l1_loss(net(prep(X[bi], True)), torch.from_numpy((Y[bi] - mu) / sd))
                opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        net.eval()
        with torch.no_grad():
            P = np.concatenate([net(prep(X[te][i:i + 64], False)).numpy() for i in range(0, te.sum(), 64)]) * sd + mu
        # average the frames of one grasp
        for g in te_g:
            m = G[te] == g
            err.append(P[m].mean(0) - Y[te][m][0]); base.append(mu - Y[te][m][0])
        print(f"fold {k}: rmse so far {np.sqrt((np.array(err) ** 2).mean(0)).round(2)} baseline {np.sqrt((np.array(base) ** 2).mean(0)).round(2)}", flush=True)
    err, base = np.array(err), np.array(base)
    print("RMSE deg per tcp axis: model", np.sqrt((err ** 2).mean(0)).round(2), "mean-baseline", np.sqrt((base ** 2).mean(0)).round(2))
    print("3D angle error: model median", np.median(np.linalg.norm(err, axis=1)).round(2), "baseline", np.median(np.linalg.norm(base, axis=1)).round(2))

if __name__ == "__main__":
    main()
