"""Check whether the Taekwondo videos actually contain Taekwondo basic movements (kick, punch, wide stance),
and whether the ArmRaise / JumpingJack videos do not. Explanatory analysis only: nothing here is a model input,
and it is not used to select the model or any setting.
Usage (repo root):  python scripts/analyze_taekwondo_moves.py
Indicators use the same ma5-preprocessed 3D keypoints as the final model (metres, y up, 30 fps) and the same
30-frame windows (stride 15). A window is flagged when the pattern appears in it (thresholds below).
 kick        : one ankle is lifted >= KICK_LIFT above the other ankle in at least MIN_FR frames
 punch       : one arm is nearly straight (elbow >= 150 deg), its wrist is between hip and shoulder height and reaches
               forward (horizontal reach perpendicular to the shoulder line) >= PUNCH_REACH of the arm length, while the
               other arm is bent (elbow <= CHAMBER_ELBOW deg), like a Taekwondo punch with the other fist pulled back.
               (A first version without the bent-arm condition also fired on ArmRaise and JumpingJack, see summary.)
 wide_stance : median horizontal ankle distance >= STANCE_RATIO x shoulder width (reported separately: other classes too)
 any_basic   : kick or punch
Writes results/taekwondo_moves_windows.csv, taekwondo_moves_videos.csv, taekwondo_moves_summary.txt"""
import sys, os, glob
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / 'scripts'))
from common import load_npz, prepare_motion, make_windows

MAN = pd.read_csv('data/video_manifest.csv').set_index('video_id')
LS, RS, LE, RE, LW, RW, LH, RH, LA, RA = 11, 12, 13, 14, 15, 16, 23, 24, 27, 28
KICK_LIFT, MIN_FR = 0.30, 3          # metres, frames
PUNCH_REACH, CHAMBER_ELBOW = 0.45, 120  # fraction of arm length, degrees
STANCE_RATIO = 1.6
SH_TOL = 0.10                        # wrist may be this much above the shoulder (m)


def angle(a, b):
    a = a / np.linalg.norm(a, axis=-1, keepdims=True); b = b / np.linalg.norm(b, axis=-1, keepdims=True)
    return np.degrees(np.arccos(np.clip((a * b).sum(-1), -1, 1)))


def frame_flags(p):
    """Per-frame boolean indicators for one video (p: T x 33 x 3, y up)."""
    sh_vec = p[:, RS, [0, 2]] - p[:, LS, [0, 2]]                         # shoulder line in the horizontal plane
    sh_w = np.linalg.norm(sh_vec, axis=1) + 1e-6
    fwd = np.stack([-sh_vec[:, 1], sh_vec[:, 0]], axis=1) / sh_w[:, None]  # horizontal direction facing front/back
    out = {}
    out['kick'] = np.abs(p[:, LA, 1] - p[:, RA, 1]) >= KICK_LIFT
    ext, elb = [], []
    for s, e, w, h in ((LS, LE, LW, LH), (RS, RE, RW, RH)):
        arm_len = np.linalg.norm(p[:, s] - p[:, e], axis=1) + np.linalg.norm(p[:, e] - p[:, w], axis=1)
        elbow = angle(p[:, s] - p[:, e], p[:, w] - p[:, e])
        reach = np.abs(((p[:, w, [0, 2]] - p[:, s, [0, 2]]) * fwd).sum(1)) / arm_len
        ext.append((elbow >= 150) & (p[:, w, 1] >= p[:, h, 1] - 0.05) & (p[:, w, 1] <= p[:, s, 1] + SH_TOL) & (reach >= PUNCH_REACH))
        elb.append(elbow)
    out['punch'] = (ext[0] & (elb[1] <= CHAMBER_ELBOW)) | (ext[1] & (elb[0] <= CHAMBER_ELBOW))
    ank = np.linalg.norm(p[:, LA, [0, 2]] - p[:, RA, [0, 2]], axis=1)
    out['stance_ratio'] = ank / sh_w
    return out


rows = []
for cls in ('Taekwondo', 'ArmRaise', 'JumpingJack'):
    for f in sorted(glob.glob(f'data/raw_keypoints/{cls}/*.npz')):
        vid = os.path.basename(f)[:-4]
        fr, pts, vis, fps = load_npz(f)
        fps = fps or float(MAN.loc[vid, 'fps'])
        m, valid = prepare_motion(fr, pts, fps, 'ma5')
        F = frame_flags(m)
        _, starts = make_windows(m.reshape(len(m), 99), valid)
        for s in starts:
            sl = slice(s, s + 30)
            kick = F['kick'][sl].sum() >= MIN_FR
            punch = F['punch'][sl].sum() >= MIN_FR
            wide = np.median(F['stance_ratio'][sl]) >= STANCE_RATIO
            rows.append(dict(cls=cls, vid=vid, split=MAN.loc[vid, 'split'], t=s / 30, kick=kick, punch=punch,
                             wide_stance=wide, any_basic=kick or punch))
W = pd.DataFrame(rows)
W.to_csv('results/taekwondo_moves_windows.csv', index=False)
cols = ['kick', 'punch', 'wide_stance', 'any_basic']
V = W.groupby(['cls', 'vid', 'split'])[cols].mean().round(3).reset_index()
V.insert(3, 'windows', W.groupby(['cls', 'vid', 'split']).size().values)
V.to_csv('results/taekwondo_moves_videos.csv', index=False)
C = W.groupby('cls')[cols].mean().round(3)
with open('results/taekwondo_moves_summary.txt', 'w') as fh:
    fh.write('Share of 30-frame windows (stride 15) that contain each basic movement, per class (all 30 videos)\n')
    fh.write(f'thresholds: kick lift>={KICK_LIFT} m, punch reach>={PUNCH_REACH} with other elbow<={CHAMBER_ELBOW}, '
             f'wide stance>={STANCE_RATIO} x shoulder width, min {MIN_FR} frames\n\n')
    fh.write(C.to_string() + '\n\n')
    fh.write('Per video (share of windows):\n' + V.to_string(index=False) + '\n')
    tk = V[V.cls == 'Taekwondo']; oth = V[V.cls != 'Taekwondo']
    fh.write(f"\nTaekwondo videos: any_basic share min {tk.any_basic.min():.3f} / median {tk.any_basic.median():.3f}\n")
    fh.write(f"Other videos:     any_basic share max {oth.any_basic.max():.3f} / median {oth.any_basic.median():.3f}\n")
print(open('results/taekwondo_moves_summary.txt').read())
