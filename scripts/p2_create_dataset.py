"""Build train/val/test windows. The split is FIXED per video in data/video_manifest.csv
(column 'split': train/val/test), so no frames of one video can leak across splits and every
experiment uses exactly the same unseen test videos."""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from common import load_npz, prepare_motion, make_features, make_windows, rot_y_rad

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(ROOT / "data" / "video_manifest.csv"))
    ap.add_argument("--raw-dir", default=str(ROOT / "data" / "raw_keypoints"))
    ap.add_argument("--out", default=str(ROOT / "data" / "dataset" / "default"))
    ap.add_argument("--post", choices=["raw", "target", "ma5"], default="target")
    ap.add_argument("--feat", choices=["xyz", "xyz+vel"], default="xyz")
    ap.add_argument("--norm", choices=["none", "scale", "yaw", "scale+yaw"], default="none",
                    help="body-size / facing-direction normalisation (see common.normalize_body)")
    ap.add_argument("--aug-copies", type=int, default=0,
                    help="extra randomly rotated / rescaled copies of every TRAIN video (val/test are never augmented)")
    ap.add_argument("--aug-yaw", type=float, default=45.0, help="max |rotation| in degrees for augmentation")
    ap.add_argument("--aug-scale", type=float, default=0.2, help="scale drawn from [1-x, 1+x] for augmentation")
    ap.add_argument("--aug-seed", type=int, default=0)
    ap.add_argument("--seq-len", type=int, default=30)
    ap.add_argument("--stride", type=int, default=15)
    ap.add_argument("--fps", type=float, default=30.0, help="fallback fps if npz has none and manifest is empty")
    a = ap.parse_args()

    df = pd.read_csv(a.manifest).fillna("")
    classes = sorted(df["class"].unique())
    labels = {c: i for i, c in enumerate(classes)}
    rng = np.random.RandomState(a.aug_seed)
    out = {s: dict(X=[], y=[], vid=[]) for s in ("train", "val", "test")}
    videos = {s: [] for s in out}
    for _, r in df.iterrows():
        p = Path(a.raw_dir) / r["class"] / f"{r['video_id']}.npz"
        if not p.exists():
            continue
        frames, pts, _vis, fps = load_npz(p)
        fps = fps or (float(r["fps"]) if str(r["fps"]) != "" else a.fps)
        motion, valid = prepare_motion(frames, pts, fps, a.post, norm=a.norm)
        W, _ = make_windows(make_features(motion, a.feat), valid, a.seq_len, a.stride)
        s = r["split"]
        vid_index = len(videos[s])
        videos[s].append(dict(video_id=r["video_id"], cls=r["class"], n_windows=int(len(W))))
        if len(W):
            out[s]["X"].append(W)
            out[s]["y"] += [labels[r["class"]]] * len(W)
            out[s]["vid"] += [vid_index] * len(W)
        if s == "train":                      # augmentation: only training videos, whole-video rotation + scale
            for _ in range(a.aug_copies):
                yaw = np.radians(rng.uniform(-a.aug_yaw, a.aug_yaw))
                sc = rng.uniform(1 - a.aug_scale, 1 + a.aug_scale)
                m2, v2 = prepare_motion(frames, rot_y_rad(pts, yaw) * sc, fps, a.post, norm=a.norm)
                W2, _ = make_windows(make_features(m2, a.feat), v2, a.seq_len, a.stride)
                if len(W2):
                    out[s]["X"].append(W2)
                    out[s]["y"] += [labels[r["class"]]] * len(W2)
                    out[s]["vid"] += [vid_index] * len(W2)

    o = Path(a.out); o.mkdir(parents=True, exist_ok=True)
    for s, d in out.items():
        if not d["X"]:
            print(f"{s}: no data"); continue
        np.save(o / f"X_{s}.npy", np.concatenate(d["X"]))
        np.save(o / f"y_{s}.npy", np.asarray(d["y"], np.int64))
        np.save(o / f"vid_{s}.npy", np.asarray(d["vid"], np.int64))
    json.dump(dict(labels=labels, videos=videos, config=vars(a)), open(o / "meta.json", "w"),
              indent=2, ensure_ascii=False)
    for s in out:
        n = sum(len(v) for v in out[s]["X"])
        print(f"{s:5s}: {len(videos[s]):2d} videos, {n:5d} windows")
    print("labels:", labels)


if __name__ == "__main__":
    main()
