"""Can lower-body movement alone separate JumpingJack from ArmRaise, and would it remove the
JumpingJack -> ArmRaise errors of the final model?  Explanatory analysis (not a model input, not used for model selection).
Usage (repo root):  python scripts/analyze_lower_body.py
Per 30-frame window (ma5 keypoints, same windows as the model) we compute lower-body indicators:
  spread_range : range of the horizontal ankle distance / shoulder width            (legs opening and closing)
  lift_range   : range of the mean ankle height (m)                                  (feet leaving the ground)
  hip_range    : range of the mean hip height (m)                                    (jumping)
  leg_speed    : mean speed of landmarks 23..32 (m/s)                                (overall lower-body motion)
Part 1: how well does each indicator separate JumpingJack from ArmRaise windows (AUC, per split)?
Part 2: two-stage rule on top of the final model: if the model says ArmRaise but leg_speed >= tau, relabel JumpingJack.
        tau is chosen on TRAIN windows only (best balanced accuracy JumpingJack vs ArmRaise); val and test are only evaluated.
Reads results/confidence_ma5_xyzvel_mlp.csv (seed-averaged predictions of the final model, val and test windows).
Writes results/lower_body_windows.csv and results/lower_body_summary.txt"""
import sys, os, glob
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / 'scripts'))
from common import load_npz, prepare_motion, make_windows

MAN = pd.read_csv('data/video_manifest.csv').set_index('video_id')
LS, RS, LA, RA, LH, RH = 11, 12, 27, 28, 23, 24
rows = []
for cls in ('ArmRaise', 'JumpingJack', 'Taekwondo'):
    for f in sorted(glob.glob(f'data/raw_keypoints/{cls}/*.npz')):
        vid = os.path.basename(f)[:-4]
        fr, pts, vis, fps = load_npz(f)
        fps = fps or float(MAN.loc[vid, 'fps'])
        m, valid = prepare_motion(fr, pts, fps, 'ma5')
        shw = np.linalg.norm(m[:, RS, [0, 2]] - m[:, LS, [0, 2]], axis=1) + 1e-6
        spread = np.linalg.norm(m[:, LA, [0, 2]] - m[:, RA, [0, 2]], axis=1) / shw
        ank = (m[:, LA, 1] + m[:, RA, 1]) / 2
        hip = (m[:, LH, 1] + m[:, RH, 1]) / 2
        speed = np.r_[0, np.linalg.norm(np.diff(m[:, 23:33], axis=0), axis=2).mean(1)] * 30
        _, starts = make_windows(m.reshape(len(m), 99), valid)
        for s in starts:
            sl = slice(s, s + 30)
            rows.append(dict(cls=cls, video_id=vid, split=MAN.loc[vid, 'split'], t_start=round(s / 30, 1),
                             spread_range=np.ptp(spread[sl]), lift_range=np.ptp(ank[sl]), hip_range=np.ptp(hip[sl]),
                             leg_speed=speed[sl].mean()))
W = pd.DataFrame(rows)
IND = ['spread_range', 'lift_range', 'hip_range', 'leg_speed']


def auc(pos, neg):
    """P(pos > neg) by ranks; 0.5 = no separation."""
    x = np.r_[pos, neg]; r = pd.Series(x).rank().values
    return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


out = []
out.append('Part 1. Separation of JumpingJack vs ArmRaise windows by lower-body indicators (AUC: 1.0 perfect, 0.5 none)\n')
tab = []
for sp in ('train', 'val', 'test'):
    jj = W[(W.cls == 'JumpingJack') & (W.split == sp)]; ar = W[(W.cls == 'ArmRaise') & (W.split == sp)]
    tab.append(dict(split=sp, n_JJ=len(jj), n_AR=len(ar), **{k: round(auc(jj[k].values, ar[k].values), 3) for k in IND}))
out.append(pd.DataFrame(tab).to_string(index=False) + '\n')
med = W[W.cls != 'Taekwondo'].groupby('cls')[IND].median().round(3)
out.append('Median indicator per class (all splits):\n' + med.to_string() + '\n')

# Part 2: where are the final model's JumpingJack -> ArmRaise errors, and what do their lower-body indicators look like?
C = pd.read_csv('results/confidence_ma5_xyzvel_mlp.csv').merge(W, on=['video_id', 't_start', 'split'], how='left')
err = C[(C.true == 'JumpingJack') & (C.pred == 'ArmRaise')]
ok = C[(C.true == 'JumpingJack') & (C.pred == 'JumpingJack')]
out.append(f'\nPart 2. Final model (seed-averaged prediction): JumpingJack -> ArmRaise windows = {len(err)} '
           f'(val {int((err.split == "val").sum())}, test {int((err.split == "test").sum())})\n')
out.append('Their lower-body indicators vs correctly classified JumpingJack windows (median):\n' +
           pd.DataFrame({'JJ->AR errors': err[IND].median(), 'JJ correct': ok[IND].median(),
                         'ArmRaise (all)': W[W.cls == 'ArmRaise'][IND].median()}).round(3).to_string() + '\n')
out.append('Error windows:\n' + err[['split', 'video_id', 't_start', 'conf'] + IND].round(3).to_string(index=False) + '\n')

# Part 3: two-stage rule, tau from train windows only
tr = W[(W.split == 'train') & (W.cls.isin(['JumpingJack', 'ArmRaise']))]
best = (0, None)
for tau in np.unique(np.round(np.quantile(tr.leg_speed, np.linspace(0.02, 0.98, 97)), 4)):
    jj = (tr[tr.cls == 'JumpingJack'].leg_speed >= tau).mean(); ar = (tr[tr.cls == 'ArmRaise'].leg_speed < tau).mean()
    if (jj + ar) / 2 > best[0]: best = ((jj + ar) / 2, tau)
tau = best[1]
out.append(f'\nPart 3. Two-stage rule: model says ArmRaise and leg_speed >= tau -> JumpingJack.  tau = {tau:.3f} m/s '
           f'(chosen on train windows only, balanced accuracy {best[0]:.3f})\n')
res = []
for sp in ('val', 'test'):
    d = C[C.split == sp].copy()
    flip = (d.pred == 'ArmRaise') & (d.leg_speed >= tau)
    d['pred2'] = np.where(flip, 'JumpingJack', d.pred)
    res.append(dict(split=sp, windows=len(d), wrong_before=int((d.pred != d.true).sum()), wrong_after=int((d.pred2 != d.true).sum()),
                    JJ_to_AR_fixed=int(((d.true == 'JumpingJack') & (d.pred == 'ArmRaise') & flip).sum()),
                    new_errors=int(((d.true != 'JumpingJack') & (d.pred == 'ArmRaise') & flip).sum()),
                    acc_before=round((d.pred == d.true).mean(), 3), acc_after=round((d.pred2 == d.true).mean(), 3)))
out.append(pd.DataFrame(res).to_string(index=False) + '\n')
W.to_csv('results/lower_body_windows.csv', index=False)
open('results/lower_body_summary.txt', 'w').write('\n'.join(out))
print('\n'.join(out))
