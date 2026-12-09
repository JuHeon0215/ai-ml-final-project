"""Shared preprocessing so training (p2/p3) and inference (p4) use identical code."""
import numpy as np

LEFT_FOOT, RIGHT_FOOT = 31, 32
TARGET_FPS = 30


def load_npz(path):
    """Raw BlazePose npz -> (frames[T], pts[T,33,3], vis[T,33], fps or None).
    Frames where pose was not detected are simply absent (as in the course p1 script)."""
    z = np.load(path, allow_pickle=True)
    arr = np.asarray(z["data"], dtype=np.float64)           # (N, 6): frame, landmark, x, y, z, vis
    order = np.lexsort((arr[:, 1], arr[:, 0]))
    arr = arr[order]
    frame_ids = arr[:, 0].astype(int)
    uniq, counts = np.unique(frame_ids, return_counts=True)
    keep = uniq[counts == 33]                               # drop frames with incomplete landmarks
    arr = arr[np.isin(frame_ids, keep)].reshape(-1, 33, 6)
    fps = float(z["fps"]) if "fps" in z.files else None
    return arr[:, 0, 0].astype(int), arr[:, :, 2:5], arr[:, :, 5], fps


def height_correct(pts):
    """Course p1_2 post-processing: lowest foot -> y=0 each frame, clamp y>=0."""
    out = pts.copy()
    ground = np.minimum(out[:, LEFT_FOOT, 1], out[:, RIGHT_FOOT, 1])
    out[:, :, 1] -= ground[:, None]
    out[:, :, 1] = np.maximum(out[:, :, 1], 0)
    return out


def resample(frames, pts, fps, target_fps=TARGET_FPS, max_gap=0.2):
    """Linear resampling to a fixed fps. valid[t] is False where the nearest detected
    frame is farther than max_gap seconds (long detection gaps are not trusted)."""
    t = frames / fps
    new_t = np.arange(t[0], t[-1] + 1e-9, 1.0 / target_fps)
    flat = pts.reshape(len(pts), -1)
    out = np.stack([np.interp(new_t, t, flat[:, j]) for j in range(flat.shape[1])], axis=1)
    i = np.clip(np.searchsorted(t, new_t), 1, len(t) - 1)
    dist = np.minimum(np.abs(new_t - t[i - 1]), np.abs(t[i] - new_t))
    return out.reshape(-1, 33, 3), dist <= max_gap


def moving_average(pts, k=5):
    if k <= 1:
        return pts
    pad = k // 2
    p = np.pad(pts, ((pad, pad), (0, 0), (0, 0)), mode="edge")
    return np.stack([p[i:i + len(pts)] for i in range(k)]).mean(axis=0)


def rot_y_rad(pts, t):
    """Rotate keypoints about the vertical (y) axis by t radians (scalar or one angle per frame)."""
    t = np.asarray(t, dtype=np.float64)
    c, s = np.cos(t), np.sin(t)
    if t.ndim:                                   # per-frame angles -> broadcast over the 33 landmarks
        c, s = c[:, None], s[:, None]
    out = pts.copy()
    out[..., 0] = c * pts[..., 0] + s * pts[..., 2]
    out[..., 2] = -s * pts[..., 0] + c * pts[..., 2]
    return out


def normalize_body(pts, scale=True, yaw=True, smooth=31):
    """Make the skeleton independent of body size and of the direction the person faces.
      scale: divide by the video's median torso length (mid-shoulder to mid-hip, 3D)  -> body-size invariant
      yaw  : rotate each frame about the vertical axis so the shoulder line lies along +x. The angle is the circular
             mean of the shoulder-line direction over `smooth` frames, so it changes slowly and does not add jitter
             to the velocities.  -> camera-yaw invariant (exact for a constant rotation of the whole video)
    It does not fix pitch/roll of the camera, nor MediaPipe's own errors in side/back views."""
    out = pts.copy()
    if yaw:
        v = out[:, 12, [0, 2]] - out[:, 11, [0, 2]]            # right shoulder - left shoulder in the x-z plane
        ang = np.arctan2(v[:, 1], v[:, 0])
        k = max(1, int(smooth)); pad = k // 2
        cs = np.pad(np.cos(ang), pad, mode="edge"); sn = np.pad(np.sin(ang), pad, mode="edge")
        ker = np.ones(k) / k
        ang_s = np.arctan2(np.convolve(sn, ker, "valid"), np.convolve(cs, ker, "valid"))
        out = rot_y_rad(out, ang_s)
    if scale:
        torso = np.linalg.norm(out[:, [11, 12]].mean(1) - out[:, [23, 24]].mean(1), axis=1)
        s = float(np.median(torso))
        if s > 1e-6:
            out = out / s
    return out


def prepare_motion(frames, pts, fps, post="target", target_fps=TARGET_FPS, norm="none"):
    """post: raw | target | ma5  (ma5 = target + 5-frame moving average).
    norm: none | scale | yaw | scale+yaw  (body-size / facing-direction normalisation, applied last)."""
    if post in ("target", "ma5"):
        pts = height_correct(pts)
    pts, valid = resample(frames, pts, fps, target_fps)
    if post == "ma5":
        pts = moving_average(pts, 5)
    if norm != "none":
        pts = normalize_body(pts, scale="scale" in norm, yaw="yaw" in norm)
    return pts, valid


def make_features(pts, feat="xyz", fps=TARGET_FPS):
    x = pts.reshape(len(pts), 99)
    if feat == "xyz":
        return x
    if feat == "xyz+vel":
        v = np.vstack([np.zeros((1, 99)), np.diff(x, axis=0)]) * fps
        return np.concatenate([x, v], axis=1)
    raise ValueError(feat)


def make_windows(feats, valid, seq_len=30, stride=15):
    cs = np.concatenate([[0], np.cumsum(~valid)])
    starts = [s for s in range(0, len(feats) - seq_len + 1, stride)
              if cs[s + seq_len] - cs[s] == 0]
    if not starts:
        return np.zeros((0, seq_len, feats.shape[1]), np.float32), []
    return np.stack([feats[s:s + seq_len] for s in starts]).astype(np.float32), starts
