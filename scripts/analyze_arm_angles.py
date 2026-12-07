"""Arm-angle summary of the windows the final model got wrong in Taekwondo_04 (explanatory only, not a model input).
Usage (repo root):  python scripts/analyze_arm_angles.py
Shoulder abduction = angle between upper arm (shoulder->elbow) and trunk-down (shoulder->hip); elbow = elbow joint angle.
Values are 30-frame window means after the ma5 preprocessing. Writes results/arm_angle_windows.csv and arm_angle_summary.txt."""
import sys, os, glob, io, contextlib
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
MAN=pd.read_csv('data/video_manifest.csv').set_index('video_id')
sys.path.insert(0, str(ROOT / 'scripts'))
from common import load_npz, prepare_motion, make_windows
LS,RS,LE,RE,LW,RW,LH,RH = 11,12,13,14,15,16,23,24
def ang(a,b):
    a=a/np.linalg.norm(a,axis=-1,keepdims=True); b=b/np.linalg.norm(b,axis=-1,keepdims=True)
    return np.degrees(np.arccos(np.clip((a*b).sum(-1),-1,1)))
def feats(p):
    out={}
    for s,e,w,h,n in ((LS,LE,LW,LH,'L'),(RS,RE,RW,RH,'R')):
        down=p[:,h]-p[:,s]; up_arm=p[:,e]-p[:,s]
        out['abd'+n]=ang(up_arm,down)                       # shoulder abduction (0=arm down, 180=arm up)
        out['elb'+n]=ang(p[:,s]-p[:,e],p[:,w]-p[:,e])        # elbow angle (180=straight)
        dn=down/np.linalg.norm(down,axis=-1,keepdims=True)
        out['wr'+n]=((p[:,w]-p[:,s])*dn).sum(-1)             # wrist along trunk-down axis; negative = above shoulder (m)
    return out
rows=[]
for cls in ('ArmRaise','JumpingJack','Taekwondo'):
    for f in sorted(glob.glob(f'data/raw_keypoints/{cls}/*.npz')):
        vid=os.path.basename(f)[:-4]
        fr,pts,vis,fps=load_npz(f)
        fps=fps or float(MAN.loc[vid,'fps'])
        m,valid=prepare_motion(fr,pts,fps,'ma5')
        F=feats(m)
        _,starts=make_windows(m.reshape(len(m),99),valid)
        for s in starts:
            sl=slice(s,s+30); d={k:v[sl] for k,v in F.items()}
            abd=np.stack([d['abdL'],d['abdR']]); 
            rows.append(dict(cls=cls,vid=vid,t=s/30,
              abd_mean=abd.mean(), abd_max=abd.max(1).mean(), abd_diffLR=np.abs(d['abdL']-d['abdR']).mean(),
              abd_range=(abd.max(1)-abd.min(1)).mean(),
              elb_mean=np.stack([d['elbL'],d['elbR']]).mean(),
              wr_min=np.stack([d['wrL'],d['wrR']]).min(), wr_mean=np.stack([d['wrL'],d['wrR']]).mean()))
df=pd.DataFrame(rows); df.to_csv('results/arm_angle_windows.csv',index=False)
_buf=io.StringIO(); _ctx=contextlib.redirect_stdout(_buf); _ctx.__enter__()
cols=['abd_mean','abd_range','abd_diffLR','elb_mean','wr_mean']
print('== class window stats (median [25%,75%]) ==')
for c,g in df.groupby('cls'):
    print(c,len(g),' '.join(f"{k}={g[k].median():.1f}[{g[k].quantile(.25):.1f},{g[k].quantile(.75):.1f}]" for k in cols))
t4=df[df.vid=='Taekwondo_04']
wrong=t4[(t4.t.round(1).isin([8.5,9.0,15.0]))]
right=t4[~t4.t.round(1).isin([0.0,8.5,9.0,15.0])]
print('== Taekwondo_04 wrong (8.5,9.0,15.0) ==');print(wrong[['t']+cols].round(1).to_string(index=False))
print('Taekwondo_04 other windows median:',' '.join(f"{k}={right[k].median():.1f}" for k in cols))
ar=df[df.cls=='ArmRaise']
# percentile of wrong windows within ArmRaise and Taekwondo distributions
for k in cols:
    for _,r in wrong.iterrows():
        pa=(ar[k]<=r[k]).mean()*100; pt=(df[df.cls=='Taekwondo'][k]<=r[k]).mean()*100
        print(f"t={r.t:.1f} {k}={r[k]:.1f}  ArmRaise pct={pa:.0f}  Taekwondo pct={pt:.0f}")

_ctx.__exit__(None,None,None)
txt=_buf.getvalue(); Path('results/arm_angle_summary.txt').write_text(txt,encoding='utf-8'); print(txt)
