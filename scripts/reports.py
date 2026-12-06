"""Confusion-matrix figure + per-class precision/recall/F1 (numpy + matplotlib only, no sklearn)."""
import numpy as np


def per_class_report(cm, names):
    cm = np.asarray(cm, float)
    lines = [f"{'class':14s} {'precision':>9s} {'recall':>7s} {'f1':>6s} {'support':>8s}"]
    for i, n in enumerate(names):
        tp, col, row = cm[i, i], cm[:, i].sum(), cm[i, :].sum()
        p = tp / col if col else 0.0
        r = tp / row if row else 0.0
        f = 2 * p * r / (p + r) if p + r else 0.0
        lines.append(f"{n:14s} {p:9.3f} {r:7.3f} {f:6.3f} {int(row):8d}")
    acc = np.trace(cm) / cm.sum() if cm.sum() else 0.0
    lines.append(f"accuracy = {acc:.3f}  (diagonal / total = {int(np.trace(cm))}/{int(cm.sum())})")
    return "\n".join(lines)


def save_confusion_png(cm, names, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cm = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(4.6, 4.2), dpi=160)
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(names))); ax.set_yticks(range(len(names)))
    ax.set_xticklabels(names, rotation=30, ha="right"); ax.set_yticklabels(names)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title, fontsize=10)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)
