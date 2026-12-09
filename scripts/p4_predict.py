"""Predict the action of an unseen video and write a copy with the predicted label overlaid.
Usage: python scripts/p4_predict.py VIDEO.mp4 checkpoints/<name>_seed0.pt [--out results/demo.mp4]
(Class names are drawn with cv2, so use ASCII class names.)"""
import argparse
from pathlib import Path
import cv2
import numpy as np
import torch
from common import prepare_motion, make_features, make_windows, TARGET_FPS
from p3_train import build_model

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video"); ap.add_argument("checkpoint")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    cfg, targs = ck["dataset_config"], ck["args"]
    id2label = {v: k for k, v in ck["labels"].items()}
    model = build_model(targs["model"], ck["seq"], ck["feat"], len(id2label), targs["hidden"], targs["dropout"])
    model.load_state_dict(ck["state"]); model.eval()

    import mediapipe as mp
    pose = mp.solutions.pose.Pose(static_image_mode=False, model_complexity=2, smooth_landmarks=True)
    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W, H = int(cap.get(3)), int(cap.get(4))
    frames_bgr, ids, pts = [], [], []
    i = 0
    while True:
        ok, f = cap.read()
        if not ok: break
        frames_bgr.append(f)
        r = pose.process(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
        if r.pose_world_landmarks:
            ids.append(i); pts.append([[l.x, -l.y, l.z] for l in r.pose_world_landmarks.landmark])
        i += 1
    cap.release()
    motion, valid = prepare_motion(np.array(ids), np.array(pts), fps, cfg["post"], norm=cfg.get("norm", "none"))
    X, starts = make_windows(make_features(motion, cfg["feat"]), valid, cfg["seq_len"], cfg["stride"])
    if len(X) == 0:
        raise SystemExit("No valid windows (too short or pose missing).")
    with torch.no_grad():
        P = torch.softmax(model(torch.from_numpy(((X - ck["mean"]) / ck["std"]).astype(np.float32))), 1).numpy()
    avg = P.mean(0)
    print("video-level prediction:", id2label[int(avg.argmax())], {id2label[k]: round(float(v), 3) for k, v in enumerate(avg)})

    centers = (np.array(starts) + cfg["seq_len"] / 2) / TARGET_FPS          # seconds
    out = Path(a.out or ROOT / "results" / f"{Path(a.video).stem}_pred.mp4")
    out.parent.mkdir(exist_ok=True)
    vw = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    for k, f in enumerate(frames_bgr):
        w = int(np.abs(centers - k / fps).argmin())
        lab, conf = id2label[int(P[w].argmax())], float(P[w].max())
        cv2.rectangle(f, (0, 0), (W, 48), (0, 0, 0), -1)
        cv2.putText(f, f"{lab} {conf:.2f} | video: {id2label[int(avg.argmax())]}", (10, 34),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        vw.write(f)
    vw.release()
    print("saved", out)


if __name__ == "__main__":
    main()
