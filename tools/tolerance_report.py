"""Where blocked plugs stop, and insertion rate predicted from the PerturbPolicy sweep + fusion errors.
Run from the repo root. Reads datasets/{sweep,sweep_loop,loop,collected}."""
import sys,glob,json,re,collections,numpy as np
sys.path.insert(0,'tools')
from analyze_sweep import tier3,end_distance
from board_geometry import quat_to_T
from fusion_data import load
from compare_fusion import tracks,est_mean
import argparse
T=lambda d: quat_to_T(d['t'],d['q_wxyz'])
rows=[]
for f in sorted(glob.glob('datasets/sweep/run_*/trial_*/perturb.json')):
    d=json.load(open(f)); tdir=f.rsplit('/',1)[0]; c,t=d['config'],d['trial']
    s=f'datasets/sweep_loop/cfg_{c:04d}.score.txt'; got=tier3(s)[t]; base=tier3(f'datasets/loop/cfg_{c:04d}.score.txt')[t]
    dist=end_distance(s,t)
    if base<75 or (dist or 0)>0.1: continue
    fr=[json.load(open(x)) for x in sorted(glob.glob(tdir+'/frame_*.json'))]
    h=[((T(x['cam_in_base'])@np.append(x['tip_in_cam']['t'],1))[2]-x['port_in_base']['t'][2])*1e3 for x in fr]
    R=T(fr[0]['port_in_base'])[:3,:3]; loc=R.T@np.array([d['dx_m'],d['dy_m'],0])*1e3
    rows.append(dict(type=d['plug_type'],mm=d['lateral_mm'],deg=abs(d['yaw_deg']),ok=got>=75,score=got,h=min(h),loc=loc[:2]))
for ty in ('sfp','sc'):
    for ok in (True,False):
        v=[r['h'] for r in rows if r['type']==ty and r['ok']==ok]
        if v: print(f"{ty} {'inserted' if ok else 'not inserted'}: n={len(v)} lowest tip height relative to port link origin mm: median {np.median(v):.1f} range {min(v):.1f}..{max(v):.1f}")
print('lateral offsets in port-frame xy (mm), 0.5 and 1.0 mm trials:')
for r in sorted(rows,key=lambda r:(r['type'],r['mm'])):
    if r['mm'] in (0.5,1.0): print('  ',r['type'],r['mm'],np.round(r['loc'],2).tolist(),'ok' if r['ok'] else f"fail {r['score']:.1f}")
# expected insertion rate = measured success-vs-offset curve applied to measured fusion errors (port error only)
base=[(c,t,s) for c in range(30) for t,s in tier3(f'datasets/loop/cfg_{c:04d}.score.txt').items()]
ns=argparse.Namespace(radius=0.008,gate=0.008,min_obs=3,val_from=24)
tk=[t for t in tracks(load('datasets/runs/det_pose480x.json','datasets/collected'),ns) if t['window']=='until tip 50 mm']
for ty,cls,mask in (('sfp',0,lambda t:t<3),('sc',1,lambda t:t==3)):
    p0=np.mean([s>=75 for c,t,s in base if mask(t)])
    xs=[0]+sorted({r['mm'] for r in rows if r['type']==ty and r['deg']==0})
    ys=[p0]+[np.mean([r['ok'] for r in rows if r['type']==ty and r['mm']==m and r['deg']==0]) for m in xs[1:]]
    mono=np.minimum.accumulate(ys)
    print(f'{ty}: zero-error insertion rate {p0:.2f} (earlier runs); curve mm {xs} -> {np.round(ys,2).tolist()}')
    for split,val in (('train',False),('held-out',True)):
        s=[t for t in tk if t['cls']==cls and t['val']==val]
        e=[1e3*np.linalg.norm(est_mean(t['obs'])[0]-t['gxy']) for t in s if t['obs'] is not None]
        pr=[float(np.interp(x,xs,mono,right=0)) for x in e]
        print(f'   {split}: port-error-only expected insertion {sum(pr)/len(s):.2f} (n={len(s)}, median err {np.median(e):.2f} mm)')
