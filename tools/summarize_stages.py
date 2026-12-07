#!/usr/bin/env python3
"""Table of finished stages: usage summarize_stages.py name [name ...]  (reads datasets/<name>_loop)."""
import glob, os, re, sys
print(f"{'stage':18s} cfgs  mean  SFPfull SCfull SCmean SCmean(no0)  zero-trials notfound forcePen")
for name in sys.argv[1:]:
    d = f"datasets/{name}_loop"
    tot, sfp, sc, zero, pen = [], [], [], 0, 0
    for f in sorted(glob.glob(d + "/cfg_*.score.txt")):
        t = open(f).read()
        m = re.search(r"^total: (\S+)", t, re.M)
        t3 = [float(x) for x in re.findall(r"tier_3:\s+score: (\S+)", t)]
        if not m or len(t3) != 3:
            continue
        tot.append(float(m.group(1))); sfp += t3[:2]; sc.append(t3[2])
        zero += sum(x <= 0 for x in t3)
        pen += sum(1 for l in t.splitlines() if "Insertion force above" in l and "Penalty not applied" not in l)
    nf = sum(open(f, errors="ignore").read().count("target port not found") for f in glob.glob(d + "/cfg_*.model.log"))
    if not tot:
        print(f"{name:18s} no results"); continue
    nz = [x for x in sc if x > 0]
    print(f"{name:18s} {len(tot):4d} {sum(tot) / len(tot):6.1f} {sum(x >= 75 for x in sfp):3d}/{len(sfp):<3d} {sum(x >= 75 for x in sc):2d}/{len(sc):<3d} "
          f"{sum(sc) / len(sc):6.1f} {sum(nz) / max(len(nz), 1):9.1f} {zero:9d} {nf:9d} {pen:7d}")
