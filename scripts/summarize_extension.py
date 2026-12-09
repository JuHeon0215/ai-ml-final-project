"""One table: final model vs the extension settings (val/test window accuracy, 5-seed mean +- std, and the
synthetic robustness of test window accuracy). Writes results/extension_summary.txt."""
import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "results"
SETTINGS = [("final (ma5, xyz+vel)", "ma5_xyzvel_mlp"), ("+ scale norm", "ma5_xyzvel_scale_mlp"),
            ("+ scale+yaw norm", "ma5_xyzvel_norm_mlp"), ("+ rotation/scale augmentation", "ma5_xyzvel_aug_mlp"),
            ("scale norm + rotation aug 45", "ma5_xyzvel_scale_aug45_mlp"),
            ("scale norm + rotation aug 90", "ma5_xyzvel_scale_aug90_mlp")]
CONDS = ["original", "yaw30", "yaw60", "yaw90", "scale0.85", "scale1.15", "speed0.8", "speed1.25"]
lines = []
head = f"{'setting':34s} {'val win':>14s} {'test win':>14s} {'val vid':>8s} {'test vid':>9s}"
lines += [head, "-" * len(head)]
for label, name in SETTINGS:
    f = R / f"{name}.json"
    if not f.exists():
        continue
    s = json.load(open(f))["summary"]
    g = lambda k: f"{s[k]['mean']:.3f}+-{s[k]['std']:.3f}"
    lines.append(f"{label:34s} {g('val_window_acc'):>14s} {g('test_window_acc'):>14s} "
                 f"{s['val_video_acc']['mean']:8.3f} {s['test_video_acc']['mean']:9.3f}")
lines += ["", "Synthetic robustness: test window accuracy (5-seed mean)", f"{'setting':34s} " + " ".join(f"{c:>9s}" for c in CONDS)]
for label, name in SETTINGS:
    f = R / f"robustness_{name}.csv"
    if not f.exists():
        continue
    d = pd.read_csv(f); d = d[d.split == "test"].set_index("condition")
    lines.append(f"{label:34s} " + " ".join(f"{d.loc[c, 'win_acc']:9.3f}" for c in CONDS))
lines += ["", "Synthetic robustness: test JumpingJack recall"]
for label, name in SETTINGS:
    f = R / f"robustness_{name}.csv"
    if not f.exists():
        continue
    d = pd.read_csv(f); d = d[d.split == "test"].set_index("condition")
    lines.append(f"{label:34s} " + " ".join(f"{d.loc[c, 'recall_JumpingJack']:9.3f}" for c in CONDS))
txt = "\n".join(lines)
(R / "extension_summary.txt").write_text(txt + "\n", encoding="utf-8")
print(txt)
