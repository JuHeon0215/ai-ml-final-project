"""Look up channel/title/length for every YouTube URL in the manifest, fill 'person_or_channel',
and warn when the same channel appears in different splits (breaks test independence) or
more than once in a class. Needs pytubefix + network.
Usage: python scripts/check_channels.py [--write]"""
import argparse
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("--manifest", default=str(ROOT / "data" / "video_manifest.csv"))
ap.add_argument("--write", action="store_true", help="save channel names into the manifest")
a = ap.parse_args()

from pytubefix import YouTube
df = pd.read_csv(a.manifest, dtype=str).fillna("")
info = {}
for i, r in df.iterrows():
    if not r["url"]:
        continue
    try:
        yt = YouTube(r["url"])
        info[i] = (yt.author, yt.title, yt.length)
        print(f"{r['video_id']:15s} {r['split']:5s} {yt.length:4d}s  {yt.author}  |  {yt.title[:50]}")
        if a.write:
            df.loc[i, "person_or_channel"] = yt.author
    except Exception as e:
        print(f"{r['video_id']:15s} lookup failed: {e}")

print("\n--- checks ---")
d = pd.DataFrame([(df.loc[i, "video_id"], df.loc[i, "class"], df.loc[i, "split"], v[0], v[2]) for i, v in info.items()],
                 columns=["video_id", "class", "split", "channel", "sec"])
ok = True
for ch, g in d.groupby("channel"):
    if len(g) > 1:
        ok = False
        print(f"same channel x{len(g)}: {ch} -> {', '.join(g.video_id)}  (splits: {', '.join(sorted(set(g.split)))})")
        if "test" in set(g.split) and len(set(g.split)) > 1:
            print("   !! test video shares a channel with train/val -> replace or accept as a limitation")
for _, r in d[d.sec < 5].iterrows():
    ok = False; print(f"too short (<5s): {r.video_id} {r.sec}s")
if ok:
    print("no shared channels, no very short videos")
if a.write:
    df.to_csv(a.manifest, index=False, encoding="utf-8"); print("manifest updated")
