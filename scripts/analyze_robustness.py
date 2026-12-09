"""Synthetic robustness check of the final model (no new videos).
Usage (repo root):  python scripts/analyze_robustness.py --prefix checkpoints/ma5_xyzvel_mlp

The stored raw keypoints of the val/test videos are perturbed BEFORE the normal preprocessing (p2 code path):
  yaw N   : skeleton rotated by N degrees around the vertical axis (a different camera angle of the same motion)
  scale S : all coordinates multiplied by S (a smaller / larger body)
  speed F : motion played F times faster (frames are treated as if the video fps were F times higher)
LIMITS: this is a simulation. It assumes the 3D keypoints would be estimated perfectly from the new viewpoint, so real
side/back views (where MediaPipe itself gets worse) are NOT covered. The model, checkpoints and thresholds are not changed.
Writes results/robustness_<name>.csv and results/robustness_<name>_summary.txt."""
import argparse, glob
from pathlib import Path
import numpy as np
import pandas as pd
from common import load_npz, prepare_motion, make_features, make_windows

ROOT = Path(__file__).resolve().parent.parent
CONDS = [("original", 0, 1.0, 1.0), ("yaw30", 30, 1.0, 1.0), ("yaw60", 60, 1.0, 1.0), ("yaw90", 90, 1.0, 1.0),
         ("scale0.85", 0, 0.85, 1.0), ("scale1.15", 0, 1.15, 1.0), ("speed0.8", 0, 1.0, 0.8), ("speed1.25", 0, 1.0, 1.25)]


def rot_y(pts, deg):
    t = np.radians(deg); c, s = np.cos(t), np.sin(t)
    out = pts.copy()
    out[..., 0] = c * pts[..., 0] + s * pts[..., 2]
    out[..., 2] = -s * pts[..., 0] + c * pts[..., 2]
    return out


def get_windows(videos, cfg, yaw=0, scale=1.0, speed=1.0):
    """videos: list of (split, video_id, cls, frames, pts, fps). Returns list of (split, video_id, cls, X)."""
    out = []
    for split, vid, cls, frames, pts, fps in videos:
        p = rot_y(pts, yaw) * scale if (yaw or scale != 1.0) else pts
        motion, valid = prepare_motion(frames, p, fps * speed, cfg["post"], norm=cfg.get("norm", "none"))
        X, _ = make_windows(make_features(motion, cfg["feat"]), valid, cfg["seq_len"], cfg["stride"])
        if len(X):
            out.append((split, vid, cls, X))
    return out


def load_videos(manifest, raw_dir, splits, default_fps):
    df = pd.read_csv(manifest).fillna("")
    vids = []
    for _, r in df[df["split"].isin(splits)].iterrows():
        p = Path(raw_dir) / r["class"] / f"{r['video_id']}.npz"
        if not p.exists():
            continue
        frames, pts, _v, fps = load_npz(p)
        fps = fps or (float(r["fps"]) if str(r["fps"]) != "" else default_fps)
        vids.append((r["split"], r["video_id"], r["class"], frames, pts, fps))
    return vids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--splits", nargs="+", default=["val", "test"])
    ap.add_argument("--manifest", default=str(ROOT / "data" / "video_manifest.csv"))
    ap.add_argument("--raw-dir", default=str(ROOT / "data" / "raw_keypoints"))
    a = ap.parse_args()

    import torch
    from p3_train import build_model
    paths = sorted(glob.glob(a.prefix + "_seed*.pt"))
    cks = [torch.load(p, map_location="cpu", weights_only=False) for p in paths]
    cfg = cks[0]["dataset_config"]; labels = cks[0]["labels"]
    names = [c for c, _ in sorted(labels.items(), key=lambda kv: kv[1])]
    models = []
    for ck in cks:
        t = ck["args"]
        m = build_model(t["model"], ck["seq"], ck["feat"], len(names), t["hidden"], t["dropout"])
        m.load_state_dict(ck["state"]); m.eval(); models.append(m)
    name = Path(a.prefix).name
    videos = load_videos(a.manifest, a.raw_dir, a.splits, cfg["fps"])

    rows = []
    for cname, yaw, scale, speed in CONDS:
        wins = get_windows(videos, cfg, yaw, scale, speed)
        for split in a.splits:
            ws = [w for w in wins if w[0] == split]
            n_win = sum(len(w[3]) for w in ws)
            acc, vacc = [], []
            rec = {n: [] for n in names}
            for ck, m in zip(cks, models):
                correct_w, correct_v, hit, tot = 0, 0, {n: 0 for n in names}, {n: 0 for n in names}
                for _, vid, cls, X in ws:
                    xs = torch.from_numpy(((X - ck["mean"]) / ck["std"]).astype(np.float32))
                    with torch.no_grad():
                        P = torch.softmax(m(xs), 1).numpy()
                    true = labels[cls]
                    ok = int((P.argmax(1) == true).sum())
                    correct_w += ok; hit[cls] += ok; tot[cls] += len(X)
                    correct_v += int(P.mean(0).argmax() == true)
                acc.append(correct_w / n_win); vacc.append(correct_v / len(ws))
                for n in names:
                    if tot[n]:
                        rec[n].append(hit[n] / tot[n])
            row = dict(condition=cname, split=split, windows=n_win, win_acc=round(float(np.mean(acc)), 3),
                       win_acc_std=round(float(np.std(acc)), 3), video_acc=round(float(np.mean(vacc)), 3))
            for n in names:
                row[f"recall_{n}"] = round(float(np.mean(rec[n])), 3) if rec[n] else float("nan")
            rows.append(row)
    d = pd.DataFrame(rows)
    (ROOT / "results").mkdir(exist_ok=True)
    d.to_csv(ROOT / "results" / f"robustness_{name}.csv", index=False)
    lines = [f"{name}: synthetic robustness (5-seed mean; see script docstring for limits)"]
    for split in a.splits:
        lines.append(f"\n[{split}]")
        lines.append(d[d.split == split].drop(columns="split").to_string(index=False))
    txt = "\n".join(lines)
    (ROOT / "results" / f"robustness_{name}_summary.txt").write_text(txt + "\n", encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
