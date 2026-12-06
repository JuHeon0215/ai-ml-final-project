"""Extract MediaPipe BlazePose 3D keypoints for every video listed in data/video_manifest.csv.
Videos are read from data/raw_videos/<filename>; if the file is missing and a url is given,
it is downloaded (needs pytubefix + network). Output: data/raw_keypoints/<class>/<video_id>.npz
(same 'data' layout as the course p1 script, plus 'fps')."""
import argparse
from pathlib import Path
import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


def extract(video_path, out_path, max_frames=None):
    import mediapipe as mp
    pose = mp.solutions.pose.Pose(static_image_mode=False, model_complexity=2, smooth_landmarks=True,
                                  min_detection_confidence=0.5, min_tracking_confidence=0.5)
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    rows, idx = [], 0
    while True:
        ok, frame = cap.read()
        if not ok or (max_frames and idx >= max_frames):
            break
        res = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if res.pose_world_landmarks:
            for i, lm in enumerate(res.pose_world_landmarks.landmark):
                rows.append([idx, i, lm.x, -lm.y, lm.z, lm.visibility])   # y flipped, as in course code
        idx += 1
    cap.release()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, data=np.asarray(rows, dtype=np.float64), fps=fps)
    detected = len(rows) // 33
    print(f"{video_path.name}: {idx} frames, {detected} detected ({100*detected/max(idx,1):.1f}%), fps {fps:.1f} -> {out_path}")


def download(url, dst):
    """Download a YouTube video to dst (needs pytubefix + network). Returns dst or None on failure."""
    try:
        from pytubefix import YouTube
        dst.parent.mkdir(parents=True, exist_ok=True)
        YouTube(url).streams.filter(file_extension="mp4").first().download(
            output_path=str(dst.parent), filename=dst.name)
        print(f"downloaded {url} -> {dst.name}")
        return dst
    except Exception as e:                      # keep going; the video can be added by hand
        print(f"[download failed] {url}: {e}")
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(ROOT / "data" / "video_manifest.csv"))
    ap.add_argument("--max-frames", type=int, default=None, help="debug: only first N frames")
    a = ap.parse_args()
    df = pd.read_csv(a.manifest).fillna("")
    for _, r in df.iterrows():
        out = ROOT / "data" / "raw_keypoints" / r["class"] / f"{r['video_id']}.npz"
        if out.exists():
            continue
        vp = ROOT / "data" / "raw_videos" / str(r["filename"])
        if r["filename"] and r["url"] and not vp.exists():
            vp = download(r["url"], vp)
        if not r["filename"] or not vp or not vp.exists():
            print(f"[skip] {r['video_id']}: video file not found ({r['filename'] or 'no filename'})")
            continue
        extract(vp, out, a.max_frames)


if __name__ == "__main__":
    main()
