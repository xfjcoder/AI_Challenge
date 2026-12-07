#!/usr/bin/env python3
"""Insertion outcome vs injected pose error (PerturbPolicy), against the unperturbed baseline.

usage: analyze_sweep.py --sweep-data datasets/sweep --sweep-marks datasets/sweep_loop \
    --base-marks datasets/loop
"""

import argparse
import collections
import glob
import json
import os
import re

DIVERGED_M = 0.1


def tier3(score_file):
    """{trial number: tier_3 score} from a sim_loop.sh .score.txt."""
    out, trial, tier = {}, None, None
    for line in open(score_file, errors="ignore"):
        line = re.sub(r"(\x1b|#033)?\[[0-9;]*m", "", line).rstrip()
        if m := re.match(r"\s*trial_(\d+):", line):
            trial = int(m.group(1))
        elif m := re.match(r"\s*tier_(\d):", line):
            tier = int(m.group(1))
        elif tier == 3 and (m := re.match(r"\s*score: (-?[\d.]+)", line)):
            out[trial], tier = float(m.group(1)), None
    return out


def end_distance(score_file, trial):
    """Final plug-port distance in m, reported only when nothing was inserted; else None."""
    text = re.sub(r"(\x1b|#033)?\[[0-9;]*m", "", open(score_file, errors="ignore").read())
    block = re.split(r"\btrial_(\d+):", text)
    for number, body in zip(block[1::2], block[2::2]):
        if int(number) == trial and (m := re.search(r"Final plug port distance: ([\d.]+)m", body)):
            return float(m.group(1))
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep-data", required=True)
    ap.add_argument("--sweep-marks", required=True)
    ap.add_argument("--base-marks", required=True)
    a = ap.parse_args()

    latest = {}  # (config, trial) -> perturbation; a rerun of a config replaces the earlier one
    for f in sorted(glob.glob(os.path.join(a.sweep_data, "run_*", "trial_*", "perturb.json"))):
        d = json.load(open(f))
        latest[d["config"], d["trial"]] = d

    groups = collections.defaultdict(list)
    skipped = []
    diverged = []  # the arm ran away: also happens without injected error, so not a tolerance result
    for (cfg, trial), d in latest.items():
        files = [os.path.join(m, f"cfg_{cfg:04d}.score.txt") for m in (a.sweep_marks, a.base_marks)]
        if not all(os.path.exists(f) for f in files):
            skipped.append((cfg, trial, "no score file"))
            continue
        got, base = (tier3(f).get(trial) for f in files)
        if got is None or base is None or base < 75:
            skipped.append((cfg, trial, f"sweep {got}, baseline {base}"))
            continue
        dist = end_distance(files[0], trial)
        if dist is not None and dist > DIVERGED_M:
            diverged.append((cfg, trial, d["plug_type"], d["lateral_mm"], d["yaw_deg"], f"{dist} m"))
            continue
        groups[d["plug_type"], d["lateral_mm"], abs(d["yaw_deg"])].append(got)

    print("only trials whose unperturbed baseline fully inserted (tier 3 = 75)")
    print(f"{'type':5s} {'lat mm':>6s} {'yaw deg':>7s} {'n':>3s} {'inserted':>9s} {'mean tier3':>10s}")
    for (t, mm, deg), v in sorted(groups.items()):
        print(f"{t:5s} {mm:6.1f} {deg:7.0f} {len(v):3d} {sum(x >= 75 for x in v):5d}/{len(v):<3d} {sum(v) / len(v):10.1f}")
    if diverged:
        print(f"excluded, arm ended > {DIVERGED_M} m from the port (cfg, trial, type, lat mm, yaw deg, distance):", diverged)
    if skipped:
        print(f"skipped {len(skipped)}:", skipped)


if __name__ == "__main__":
    main()
