"""Confidence (max of the seed-averaged softmax) of correct vs wrong windows.
Usage (from the repo root):
    python scripts/analyze_confidence.py --prefix checkpoints/ma5_xyzvel_mlp
Writes results/confidence_<name>.csv (one row per window) and results/confidence_<name>_summary.txt.
Descriptive analysis only: it is NOT used for model selection or threshold tuning on val/test."""
import argparse, glob
from pathlib import Path
import numpy as np
import pandas as pd
from common import load_npz, prepare_motion, make_features, make_windows, TARGET_FPS

ROOT = Path(__file__).resolve().parent.parent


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

    df = pd.read_csv(a.manifest).fillna("")
    rows = []
    for split in a.splits:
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
            P = []
            with torch.no_grad():
                for ck, m in zip(cks, models):
                    xs = torch.from_numpy(((X - ck["mean"]) / ck["std"]).astype(np.float32))
                    P.append(torch.softmax(m(xs), 1).numpy())
            ens = np.stack(P).mean(0)
            true = labels[r["class"]]
            for k, s in enumerate(starts):
                rows.append(dict(split=split, video_id=r["video_id"], true=r["class"], t_start=round(s / TARGET_FPS, 2),
                                 pred=names[int(ens[k].argmax())], conf=round(float(ens[k].max()), 4),
                                 correct=bool(ens[k].argmax() == true)))
    d = pd.DataFrame(rows)
    (ROOT / "results").mkdir(exist_ok=True)
    d.to_csv(ROOT / "results" / f"confidence_{name}.csv", index=False)

    lines = [f"{name}: confidence = max of seed-averaged softmax per window"]
    for label, g in [("val+test", d)] + [(s, d[d.split == s]) for s in a.splits]:
        ok, bad = g[g.correct], g[~g.correct]
        lines.append(f"[{label}] windows={len(g)} correct={len(ok)} wrong={len(bad)}")
        lines.append(f"   correct: mean {ok.conf.mean():.3f} median {ok.conf.median():.3f}")
        if len(bad):
            lines.append(f"   wrong  : mean {bad.conf.mean():.3f} median {bad.conf.median():.3f}  "
                         f"min {bad.conf.min():.3f} max {bad.conf.max():.3f}")
        for th in (0.6, 0.7, 0.8, 0.9):
            lines.append(f"   conf < {th}: wrong {int((bad.conf < th).sum())}/{len(bad)}  "
                         f"correct {int((ok.conf < th).sum())}/{len(ok)} ({(ok.conf < th).mean() * 100:.1f}%)")
    lines.append("wrong windows:")
    for _, r in d[~d.correct].iterrows():
        lines.append(f"   {r.split:5s} {r.video_id:16s} t={r.t_start:5.1f}s true={r.true} pred={r.pred} conf={r.conf:.3f}")
    txt = "\n".join(lines)
    (ROOT / "results" / f"confidence_{name}_summary.txt").write_text(txt + "\n", encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
