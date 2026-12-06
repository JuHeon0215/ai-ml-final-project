"""Train MLP / LSTM / GRU action classifiers on the windows from p2.
Reports window-level and video-level (mean softmax over a video's windows) accuracy on val AND the
unseen test videos, over several seeds (mean +- std)."""
import argparse, json, random
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
from reports import per_class_report, save_confusion_png


class MLP(nn.Module):
    def __init__(self, seq, feat, n, hidden=128, drop=0.3):
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(seq * feat, hidden), nn.ReLU(), nn.Dropout(drop),
                                 nn.Linear(hidden, 64), nn.ReLU(), nn.Dropout(drop), nn.Linear(64, n))
    def forward(self, x): return self.net(x)


class RNNNet(nn.Module):
    def __init__(self, feat, n, kind="lstm", hidden=128, drop=0.3):
        super().__init__()
        self.rnn = (nn.LSTM if kind == "lstm" else nn.GRU)(feat, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(hidden, n))
    def forward(self, x):
        out, _ = self.rnn(x)
        return self.head(out[:, -1])


def build_model(kind, seq, feat, n, hidden, drop):
    return MLP(seq, feat, n, hidden, drop) if kind == "mlp" else RNNNet(feat, n, kind, hidden, drop)


@torch.no_grad()
def predict_proba(model, X, dev):
    model.eval()
    return torch.cat([torch.softmax(model(torch.from_numpy(X[i:i + 512]).to(dev)), 1).cpu()
                      for i in range(0, len(X), 512)]).numpy()


def evaluate(model, X, y, vid, dev, n_cls):
    p = predict_proba(model, X, dev)
    win_acc = float((p.argmax(1) == y).mean())
    wcm = np.zeros((n_cls, n_cls), int)
    for t, q in zip(y, p.argmax(1)):
        wcm[t, q] += 1
    vids = np.unique(vid)
    vp = np.stack([p[vid == v].mean(0) for v in vids])
    vy = np.array([y[vid == v][0] for v in vids])
    cm = np.zeros((n_cls, n_cls), int)
    for t, q in zip(vy, vp.argmax(1)):
        cm[t, q] += 1
    return dict(window_acc=win_acc, window_confusion=wcm.tolist(), video_acc=float((vp.argmax(1) == vy).mean()),
                video_confusion=cm.tolist(), wrong_videos=[int(v) for v, t, q in zip(vids, vy, vp.argmax(1)) if t != q])


def run(args, seed, ds, meta, dev):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    n = len(meta["labels"])
    Xtr, ytr = ds["train"][:2]
    mean, std = Xtr.mean((0, 1), keepdims=True), Xtr.std((0, 1), keepdims=True) + 1e-6
    norm = lambda X: ((X - mean) / std).astype(np.float32)
    D = {s: (norm(v[0]), *v[1:]) for s, v in ds.items()}   # val/test may be absent in tiny smoke tests
    model = build_model(args.model, Xtr.shape[1], Xtr.shape[2], n, args.hidden, args.dropout).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.wd)
    lossf = nn.CrossEntropyLoss()
    Xt, yt = torch.from_numpy(D["train"][0]), torch.from_numpy(D["train"][1])
    best, best_state = -1, None
    for ep in range(args.epochs):
        model.train()
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), args.batch):
            b = perm[i:i + args.batch]
            opt.zero_grad()
            lossf(model(Xt[b].to(dev)), yt[b].to(dev)).backward()
            opt.step()
        va = evaluate(model, *D["val"], dev, n)["window_acc"] if "val" in D else -ep   # no val: keep last epoch
        if va > best:
            best, best_state = va, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    res = dict(seed=seed, best_val_window_acc=best)
    for split in ("val", "test"):
        if split in D:
            res[split] = evaluate(model, *D[split], dev, n)
    ck = ROOT / "checkpoints" / f"{args.name}_seed{seed}.pt"
    ck.parent.mkdir(exist_ok=True)
    torch.save(dict(state=best_state, args=vars(args), mean=mean, std=std, labels=meta["labels"],
                    seq=Xtr.shape[1], feat=Xtr.shape[2], dataset_config=meta["config"]), ck)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "dataset" / "default"))
    ap.add_argument("--model", choices=["mlp", "lstm", "gru"], default="mlp")
    ap.add_argument("--name", default=None)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    args = ap.parse_args()
    d = Path(args.data)
    args.name = args.name or f"{d.name}_{args.model}"
    meta = json.load(open(d / "meta.json"))
    ds = {s: tuple(np.load(d / f"{k}_{s}.npy") for k in ("X", "y", "vid"))
          for s in ("train", "val", "test") if (d / f"X_{s}.npy").exists()}
    if "train" not in ds:
        raise SystemExit("No training windows found. Check video_manifest.csv and run p2 first.")
    dev = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    runs = [run(args, s, ds, meta, dev) for s in args.seeds]
    summ = {}
    for split in ("val", "test"):
        for m in ("window_acc", "video_acc"):
            if split not in runs[0]:
                continue
            v = np.array([r[split][m] for r in runs])
            summ[f"{split}_{m}"] = dict(mean=float(v.mean()), std=float(v.std()))
    out = ROOT / "results" / f"{args.name}.json"
    out.parent.mkdir(exist_ok=True)
    json.dump(dict(args=vars(args), summary=summ, runs=runs, videos=meta["videos"]), open(out, "w"), indent=2, ensure_ascii=False)
    for k, v in summ.items():
        print(f"{args.name:28s} {k:18s} {v['mean']:.3f} +- {v['std']:.3f}")
    names = [c for c, _ in sorted(meta["labels"].items(), key=lambda kv: kv[1])]
    for split in ("val", "test"):
        if split not in runs[0]:
            continue
        for level, key in (("window", "window_confusion"), ("video", "video_confusion")):
            cm = np.sum([r[split][key] for r in runs], axis=0)
            png = ROOT / "results" / f"{args.name}_cm_{split}_{level}.png"
            save_confusion_png(cm, names, png, f"{args.name} | {split} | {level}-level (sum of {len(runs)} seeds)")
            txt = per_class_report(cm, names)
            (ROOT / "results" / f"{args.name}_report_{split}_{level}.txt").write_text(txt, encoding="utf-8")
            if level == "window":
                print(f"\n[{split} / window-level, sum of {len(runs)} seeds]\n{txt}")
        print(f"saved confusion matrices -> results/{args.name}_cm_{split}_*.png")


if __name__ == "__main__":
    main()
