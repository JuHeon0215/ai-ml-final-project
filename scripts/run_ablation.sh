#!/usr/bin/env bash
# E0 분리 실험(A1~A4)과 속도·높이 보정 분리 실험(B1~B2). exp 폴더에서 실행: bash scripts/run_ablation.sh
set -e
python scripts/p2_create_dataset.py --post raw    --feat xyz     --out data/dataset/raw_xyz
python scripts/p2_create_dataset.py --post raw    --feat xyz+vel --out data/dataset/raw_xyzvel
python scripts/p2_create_dataset.py --post target --feat xyz+vel --out data/dataset/target_xyzvel

# A: 베이스라인(raw, xyz, 30 epoch, 배치 16, wd 0, dropout 0)에서 학습 설정을 하나씩만 바꿈
python scripts/p3_train.py --data data/dataset/raw_xyz --model mlp --name abl_A1_epochs60 --epochs 60 --batch 16 --wd 0    --dropout 0
python scripts/p3_train.py --data data/dataset/raw_xyz --model mlp --name abl_A2_batch64  --epochs 30 --batch 64 --wd 0    --dropout 0
python scripts/p3_train.py --data data/dataset/raw_xyz --model mlp --name abl_A3_dropout  --epochs 30 --batch 16 --wd 0    --dropout 0.3
python scripts/p3_train.py --data data/dataset/raw_xyz --model mlp --name abl_A4_wd       --epochs 30 --batch 16 --wd 1e-4 --dropout 0

# B: 최종 학습 설정(60 epoch, 배치 64, wd 1e-4, dropout 0.3)에서 입력 쪽만 바꿈
python scripts/p3_train.py --data data/dataset/raw_xyzvel    --model mlp --name abl_B1_raw_vel    # 높이 보정·이동평균 없이 속도만
python scripts/p3_train.py --data data/dataset/target_xyzvel --model mlp --name abl_B2_target_vel # 높이 보정 + 속도, 이동평균 없음
echo "done"
