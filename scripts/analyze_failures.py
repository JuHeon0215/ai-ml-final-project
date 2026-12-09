"""Per-video failure analysis for a trained configuration (all seeds).
Usage (from exp/):
    python scripts/analyze_failures.py --prefix checkpoints/ma5_xyzvel_mlp
For every val/test video it re-computes the windows exactly like p2, runs every seed's checkpoint,
and writes into results/:
    failure_<name>_videos.csv      window accuracy per video (mean over seeds) + video-level prediction
    failure_<name>_segments.txt    time ranges (seconds) where the seed-averaged prediction is wrong
    failure_<name>_<split>_timeline.png   predicted class per window over time (red outline = wrong)
"""
import argparse, glob
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Patch
from common import load_npz, prepare_motion, make_features, make_windows, TARGET_FPS

ROOT = Path(__file__).resolve().parent.parent
COLORS = ["#4c78a8", "#f58518", "#54a24b", "#b279a2", "#9d755d"]


def wrong_segments(correct, starts, seq_len, fps=TARGET_FPS):
    """Contiguous runs of wrong windows -> [(t_start, t_end, first_idx, last_idx)] in seconds."""
    segs, i, n = [], 0, len(correct)
    while i < n:
        if correct[i]:
            i += 1; continue
        j = i
        while j + 1 < n and not correct[j + 1]:
            j += 1
        segs.append((starts[i] / fps, (starts[j] + seq_len) / fps, i, j))
        i = j + 1
    return segs


def draw_timeline(rows, names, seq_len, stride, path, title):
    """rows: list of dict(video_id, cls, starts, pred, correct)"""
    fig, ax = plt.subplots(figsize=(10, 0.55 * len(rows) + 1.4))
    pad = (seq_len - stride) / 2 / TARGET_FPS
    for y, r in enumerate(rows):
        for s, p, ok in zip(r["starts"], r["pred"], r["correct"]):
            ax.add_patch(Rectangle((s / TARGET_FPS + pad, y + 0.1), stride / TARGET_FPS, 0.8,
                                   facecolor=COLORS[p % len(COLORS)], edgecolor="none" if ok else "red",
                                   linewidth=0 if ok else 1.6))
    ax.set_ylim(0, len(rows)); ax.invert_yaxis()
    ax.set_xlim(0, max((r["starts"][-1] + seq_len) / TARGET_FPS for r in rows if len(r["starts"])) + 0.5)
    ax.set_yticks([i + 0.5 for i in range(len(rows))])
    ax.set_yticklabels([f"{r['video_id']} (true: {r['cls']})" for r in rows], fontsize=8)
    ax.set_xlabel("time (s)")
    ax.set_title(title, fontsize=10)
    ax.legend(handles=[Patch(color=COLORS[i % len(COLORS)], label=n) for i, n in enumerate(names)]
              + [Patch(facecolor="white", edgecolor="red", label="wrong window")],
              loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=len(names) + 1, fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", required=True, help="e.g. checkpoints/ma5_xyzvel_mlp (seed files are <prefix>_seed*.pt)")
    ap.add_argument("--splits", nargs="+", default=["val", "test"])
    ap.add_argument("--manifest", default=str(ROOT / "data" / "video_manifest.csv"))
    ap.add_argument("--raw-dir", default=str(ROOT / "data" / "raw_keypoints"))
    ap.add_argument("--name", default=None)
    a = ap.parse_args()

    import torch
    from p3_train import build_model
    paths = sorted(glob.glob(a.prefix + "_seed*.pt"))
    if not paths:
        raise SystemExit(f"no checkpoints match {a.prefix}_seed*.pt")
    cks = [torch.load(p, map_location="cpu", weights_only=False) for p in paths]
    cfg = cks[0]["dataset_config"]
    labels = cks[0]["labels"]; names = [c for c, _ in sorted(labels.items(), key=lambda kv: kv[1])]
    models = []
    for ck in cks:
        t = ck["args"]
        m = build_model(t["model"], ck["seq"], ck["feat"], len(names), t["hidden"], t["dropout"])
        m.load_state_dict(ck["state"]); m.eval(); models.append(m)
    name = a.name or Path(a.prefix).name
    print(f"{name}: {len(models)} seeds, post={cfg['post']} feat={cfg['feat']}")

    df = pd.read_csv(a.manifest).fillna("")
    out_rows, seg_lines = [], []
    for split in a.splits:
        tl = []
        for _, r in df[df["split"] == split].iterrows():
            p = Path(a.raw_dir) / r["class"] / f"{r['video_id']}.npz"
            if not p.exists():
                continue
            frames, pts, _v, fps = load_npz(p)
            fps = fps or (float(r["fps"]) if str(r["fps"]) != "" else cfg["fps"])
            motion, valid = prepare_motion(frames, pts, fps, cfg["post"], norm=cfg.get("norm", "none"))
            X, starts = make_windows(make_features(motion, cfg["feat"]), valid, cfg["seq_len"], cfg["stride"])
            if len(X) == 0:
                continue
            true = labels[r["class"]]
            P = []
            with torch.no_grad():
                for ck, m in zip(cks, models):
                    xs = torch.from_numpy(((X - ck["mean"]) / ck["std"]).astype(np.float32))
                    P.append(torch.softmax(m(xs), 1).numpy())
            P = np.stack(P)                                  # (seeds, windows, classes)
            per_seed_acc = (P.argmax(2) == true).mean(1)     # (seeds,)
            ens = P.mean(0); pred = ens.argmax(1); correct = pred == true
            vid_pred = names[int(ens.mean(0).argmax())]
            out_rows.append(dict(split=split, video_id=r["video_id"], true=r["class"], n_windows=len(X),
                                 win_acc_mean_over_seeds=round(float(per_seed_acc.mean()), 3),
                                 win_acc_min_seed=round(float(per_seed_acc.min()), 3),
                                 win_acc_ensemble=round(float(correct.mean()), 3),
                                 video_pred=vid_pred, video_correct=bool(vid_pred == r["class"])))
            tl.append(dict(video_id=r["video_id"], cls=r["class"], starts=starts, pred=pred, correct=correct))
            for t0, t1, i, j in wrong_segments(correct, starts, cfg["seq_len"]):
                cnt = np.bincount(pred[i:j + 1], minlength=len(names))
                seg_lines.append(f"{split:5s} {r['video_id']:16s} (true {r['class']}) wrong {t0:6.1f}s-{t1:6.1f}s "
                                 f"-> predicted {names[int(cnt.argmax())]}  ({j - i + 1} windows)")
        if tl:
            draw_timeline(tl, names, cfg["seq_len"], cfg["stride"],
                          ROOT / "results" / f"failure_{name}_{split}_timeline.png",
                          f"{name} | {split} | seed-averaged prediction per window")
    res = pd.DataFrame(out_rows)
    (ROOT / "results").mkdir(exist_ok=True)
    res.to_csv(ROOT / "results" / f"failure_{name}_videos.csv", index=False)
    txt = "\n".join(seg_lines) if seg_lines else "no wrong windows (seed-averaged prediction)"
    (ROOT / "results" / f"failure_{name}_segments.txt").write_text(txt + "\n", encoding="utf-8")
    print(res.to_string(index=False)); print("\n" + txt)
    print(f"\nsaved results/failure_{name}_*")


if __name__ == "__main__":
    main()
