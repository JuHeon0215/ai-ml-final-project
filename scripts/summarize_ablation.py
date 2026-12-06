"""results/ 의 json을 읽어 분리 실험 표를 출력한다. 실행: python scripts/summarize_ablation.py"""
import json
from pathlib import Path
R = Path(__file__).resolve().parent.parent / "results"
rows = [("baseline_mlp", "베이스라인 (raw, xyz, 30ep, b16, wd0, do0)"),
        ("abl_A1_epochs60", "A1 epoch 60만 변경"), ("abl_A2_batch64", "A2 배치 64만 변경"),
        ("abl_A3_dropout", "A3 dropout 0.3만 변경"), ("abl_A4_wd", "A4 weight decay 1e-4만 변경"),
        ("raw_xyz_mlp", "E0 전부 변경 (60ep, b64, wd1e-4, do0.3)"),
        ("abl_B1_raw_vel", "B1 raw + 속도 (최종 학습 설정)"), ("target_xyz_mlp", "E1 높이 보정 + 위치"),
        ("abl_B2_target_vel", "B2 높이 보정 + 속도 (ma5 없음)"), ("ma5_xyzvel_mlp", "최종 ma5 + 속도")]
print(f"{'설정':46s} {'val':>14s} {'test':>14s} {'test seed 범위':>15s} {'test JJ recall':>14s}")
for name, desc in rows:
    f = R / f"{name}.json"
    if not f.exists():
        print(f"{desc:46s} (없음)"); continue
    d = json.load(open(f)); s = d["summary"]
    t = [r["test"]["window_acc"] for r in d["runs"]]
    cm = [[0]*3 for _ in range(3)]
    for r in d["runs"]:
        for i in range(3):
            for j in range(3): cm[i][j] += r["test"]["window_confusion"][i][j]
    rec = cm[1][1] / sum(cm[1])
    v, te = s["val_window_acc"], s["test_window_acc"]
    print(f"{desc:46s} {v['mean']:.3f}±{v['std']:.3f}  {te['mean']:.3f}±{te['std']:.3f}   {min(t):.3f}~{max(t):.3f}      {rec:.3f}")
