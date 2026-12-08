# Video-based Human Action Recognition (MediaPipe 3D Keypoints)

인공지능과 머신러닝 기말 프로젝트 | 오주헌 (20232705)

영상에서 MediaPipe BlazePose로 3D 키포인트를 추출하고, PyTorch 분류기로 동작을 인식합니다.
분류 클래스는 **Taekwondo(태극 품새) / ArmRaise / JumpingJack** 3개이고, 클래스당 영상 10개(총 30개)를 사용했습니다.

> 원본 영상과 데모 영상은 개인정보·저작권 문제로 저장소에 포함하지 않았습니다.
> `data/video_manifest.csv`에 영상 출처(YouTube URL 또는 직접 촬영)와 **영상 단위로 고정한 train/val/test 분할**이 기록되어 있습니다.
> 추출된 키포인트는 `data/raw_keypoints/`에 있어 영상 없이도 p2–p4 학습과 평가를 재현할 수 있습니다.

## 1. Setup

- Python 3.9 (conda 환경 `ai_ml`에서 개발)

```bash
pip install -r requirements.txt
```

## 2. Project structure

```
scripts/
  common.py              공통 전처리 (높이 보정, 30fps 리샘플링, 이동평균, 특징, 슬라이딩 윈도우)
  p1_batch_extract.py    영상 -> BlazePose 3D 키포인트 (data/raw_keypoints/<class>/<id>.npz)
  p2_create_dataset.py   키포인트 -> 학습 데이터셋 (manifest의 분할을 그대로 사용)
  p3_train.py            MLP / LSTM / GRU 학습, 평가, 혼동행렬 저장
  p4_predict.py          새 영상 추론 + 예측 라벨 오버레이 영상 생성
  reports.py             혼동행렬 PNG, precision/recall/F1
  check_channels.py      영상 채널 확인 (같은 채널이 train/test에 섞이는지 점검)
  analyze_failures.py    영상별 평가와 틀린 구간 분석 (results/failure_*)
  analyze_arm_angles.py  Taekwondo_04 오분류 구간의 팔 각도 요약 (results/arm_angle_*)
  analyze_confidence.py  맞은/틀린 윈도우의 확신도 비교 (results/confidence_*)
  analyze_robustness.py  키포인트를 회전·크기·속도로 변형한 합성 로버스트니스 평가 (results/robustness_*)
  run_ablation.sh        원인 분리 실험 실행 (6.4절)
  summarize_ablation.py  results/*.json에서 분리 실험 표 출력
data/
  video_manifest.csv     영상 목록, 출처, 분할
  raw_keypoints/         추출된 키포인트
checkpoints/             학습된 모델 가중치 (seed별)
results/                 정확도 JSON, 혼동행렬 PNG, 클래스별 리포트
```

## 3. How to run (저장소 루트에서 실행)

재실행 순서는 **p1 → p2 → p3 → p4**입니다. 수업의 p1_2(후처리)에 해당하는 전처리는 `scripts/common.py`에 합쳐져 있어 p2 단계에서 실행됩니다.

```bash
# (선택) 영상이 data/raw_videos/ 에 있을 때만 필요. 키포인트는 이미 data/raw_keypoints/ 에 있음
python scripts/p1_batch_extract.py

# 최종 설정: 높이 보정 + 30fps 리샘플링 + 이동평균(5프레임) + 위치와 속도 특징, 윈도우 30프레임 / stride 15
python scripts/p2_create_dataset.py --post ma5 --feat xyz+vel --out data/dataset/ma5_xyzvel

# 학습 (5 seeds, val 기준으로 best epoch 선택)
python scripts/p3_train.py --data data/dataset/ma5_xyzvel --model mlp
```

`--post`는 `raw` / `target` / `ma5`, `--feat`는 `xyz` / `xyz+vel`, `--model`은 `mlp` / `lstm` / `gru`를 지원합니다.
비교 실험은 같은 명령에서 옵션과 `--out` 경로만 바꿔 실행했습니다.

## 4. Demo (예측 라벨 오버레이)

```bash
python scripts/p4_predict.py <input_video.mp4> checkpoints/ma5_xyzvel_mlp_seed0.pt
```

영상에서 키포인트를 추출하고 윈도우별 예측의 평균으로 최종 라벨을 정한 뒤,
예측 라벨이 표시된 영상을 저장합니다 (`--out`으로 경로 지정 가능).

test에 속한 직접 촬영 영상(학습에 쓰지 않음)에서의 영상 단위 예측:

| 영상 | 예측 | 확률 |
|---|---|---|
| JumpingJack_09 | JumpingJack | 0.972 |
| ArmRaise_09 | ArmRaise | 0.998 |

## 5. Method

| 항목 | 내용 |
|---|---|
| 키포인트 | MediaPipe BlazePose 3D world landmarks (33 x 3) |
| 전처리 | 가장 낮은 발을 y=0으로 보정, 30fps 선형 보간, 5프레임 이동평균(ma5) |
| 입력 | 30프레임 윈도우(1초), stride 15, 특징 198차원 (xyz 99 + 속도 99) |
| 모델 | MLP (Flatten -> 128 -> 64 -> 3, ReLU, Dropout 0.3) |
| 학습 | Adam, lr 1e-3, weight decay 1e-4, batch 64, 60 epochs, 5 seeds |
| 평가 | 영상 단위 분할, val로 설정과 epoch 선택, test는 마지막에만 사용 |
| 영상 단위 예측 | 영상 내 윈도우 softmax 평균 |

**데이터 분할 원칙**
- 프레임이 아니라 **영상 단위**로 train/val/test를 나눕니다 (프레임 단위 분할은 같은 영상이 train/test에 섞여 누수가 생김).
- 같은 채널/사람의 영상은 같은 분할에만 넣어, test가 train과 독립이 되도록 했습니다.
- 직접 촬영 영상은 세션(옷·장소)별로 나눠, 세션 A, B는 train, 세션 C는 test에 넣었습니다.

**데이터 구성**: train 17 / val 6 / test 7 영상 (윈도우 914 / 337 / 271개).

## 6. Results

5개 seed 평균 ± 표준편차입니다. window acc는 윈도우 단위, video acc는 영상 단위(영상 내 윈도우 평균 예측)입니다.

### 6.0 베이스라인과의 비교와 실험 요약

제공된 베이스라인 MLP(flatten 30x99 -> 128 -> 64 -> 3, 30 epoch, 배치 16, lr 1e-3, 후처리 없음, 위치만)와 같은 설정을 이 저장소의 `p3_train.py`로 실행해 비교했습니다 (같은 분할, 같은 seed 5개, val 기준 best epoch).

```bash
python scripts/p2_create_dataset.py --post raw --feat xyz --out data/dataset/raw_xyz
python scripts/p3_train.py --data data/dataset/raw_xyz --model mlp --name baseline_mlp \
  --epochs 30 --batch 16 --wd 0 --dropout 0
```

| 모델 | Val window acc | Test window acc | Test video acc |
|---|---|---|---|
| 베이스라인 MLP | 0.838 ± 0.011 | 0.962 ± 0.004 | 1.000 |
| 최종 (ma5 + xyz+vel, MLP) | 0.944 ± 0.003 | 0.987 ± 0.004 | 1.000 |

틀린 윈도우는 test 1,355개 중 51개에서 17개로, val 1,685개 중 273개에서 94개로 줄었습니다. 베이스라인은 val에서 ArmRaise 윈도우의 34%(202/595)를 Taekwondo로 오분류했습니다. val에서는 크게 나아졌지만 test는 차이가 작은데, test 영상이 7개뿐이라 val과 함께 봐야 합니다.

각 실험은 진단, 바꾼 것, 결과, 해석 순서로 정리했습니다 (5 seed 평균).

| 실험 | 진단 | 바꾼 것 | 결과 | 해석 |
|---|---|---|---|---|
| E0 | 베이스라인 val에서 ArmRaise 34%가 Taekwondo로 오분류 | 학습 설정 묶음 (60 epoch, 배치 64, dropout 0.3, weight decay 1e-4) | val 0.838 -> 0.900, test 0.962 -> 0.920 (JumpingJack recall 0.752) | val은 올랐지만 test는 내려갔다. 6.4의 분리 실험에서 val 상승은 대부분 배치 64, test 하락은 배치 64와 dropout 0.3에서 왔다 |
| E1 | raw의 test JumpingJack recall이 낮음 | 높이 보정 | val 0.900 -> 0.930, test 0.920 -> 0.959 (recall 0.752 -> 0.928) | 점프의 수직 이동이 입력에 드러난 효과일 수 있다. 속도를 함께 쓸 때는 높이 보정의 test 효과가 없다 (6.4의 B1, B2) |
| E2 | 좌표 떨림을 줄일 필요가 있을 것이라고 가정 | 5프레임 이동평균 | val 0.930 -> 0.929, test 0.959 -> 0.960 | 위치만 쓸 때는 효과가 확인되지 않았다 (표준편차 안). 속도와 함께 쓰면 test 0.976 -> 0.987로 소폭 올랐다 (6.4, 영상 7개 기준). 해롭지 않아 유지 |
| E3 | ma5 + xyz test 오류 54개 중 22개가 ArmRaise_09의 9–15.5초 (JumpingJack으로 오분류) | 속도 특징 추가 (198차원) | val 0.929 -> 0.944, test 0.960 -> 0.987 (오류 54 -> 17) | 팔 동작이 같고 하체만 다른 쌍에서 속도가 도움이 되었다. 높이 보정과 이동평균 없이 속도만 더해도 test 0.920 -> 0.976 (6.4의 B1) |
| E4 | 위치만 쓴 LSTM의 seed 편차가 큼 | MLP를 LSTM, GRU로 교체 (같은 입력) | val 0.938–0.947, test 0.977–0.991 | 모델 간 우열을 가리기 어렵다. 가장 단순한 MLP 선택 |

### 6.1 후처리 비교 (MLP, xyz)

| 후처리 | Val window acc | Test window acc | Test JumpingJack recall |
|---|---|---|---|
| raw | 0.900 ± 0.009 | 0.920 ± 0.025 | 0.752 |
| target | 0.930 ± 0.006 | 0.959 ± 0.010 | 0.928 |
| ma5 | 0.929 ± 0.004 | 0.960 ± 0.014 | 0.952 |

### 6.2 특징 x 모델 비교 (후처리 ma5)

| 모델 | xyz: Val | xyz: Test | xyz+vel: Val | xyz+vel: Test |
|---|---|---|---|---|
| MLP | 0.929 ± 0.004 | 0.960 ± 0.014 | 0.944 ± 0.003 | 0.987 ± 0.004 |
| GRU | 0.919 ± 0.021 | 0.949 ± 0.026 | 0.938 ± 0.004 | 0.991 ± 0.004 |
| LSTM | 0.915 ± 0.036 | 0.943 ± 0.041 | 0.947 ± 0.004 | 0.977 ± 0.013 |

영상 단위 정확도(test)는 LSTM(xyz)만 0.971 ± 0.057이고 나머지 설정은 모두 1.000입니다.

### 6.3 최종 설정 (ma5 + xyz+vel, MLP)

Test, 윈도우 단위 (5 seeds 합산)

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| ArmRaise | 0.970 | 0.995 | 0.982 | 390 |
| JumpingJack | 0.991 | 0.973 | 0.982 | 335 |
| Taekwondo | 0.997 | 0.990 | 0.994 | 630 |

Val, 윈도우 단위 (5 seeds 합산)

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| ArmRaise | 0.912 | 0.945 | 0.928 | 595 |
| JumpingJack | 0.975 | 0.933 | 0.954 | 420 |
| Taekwondo | 0.955 | 0.951 | 0.953 | 670 |

혼동행렬 이미지는 `results/` 폴더에 있습니다 (`<설정>_cm_{val,test}_{window,video}.png`).
클래스별 precision/recall/F1은 `results/*_report_*.txt`, 전체 수치는 `results/*.json`에 있습니다.

### 6.4 원인 분리 실험

E0(학습 설정 묶음)과 E3(속도 특징)의 원인을 가르기 위해 한 번에 하나씩만 바꿨습니다 (`scripts/run_ablation.sh`, 표는 `scripts/summarize_ablation.py`로 출력, 5 seed 평균).
A는 베이스라인(raw, 위치만, 30 epoch, 배치 16, weight decay 0, dropout 0)에서 학습 설정 하나만, B는 최종 학습 설정(60 epoch, 배치 64, weight decay 1e-4, dropout 0.3)에서 입력만 바꾼 것입니다.

| 설정 | Val window acc | Test window acc | Test JumpingJack recall |
|---|---|---|---|
| 베이스라인 | 0.838 ± 0.011 | 0.962 ± 0.004 | 0.964 |
| A1 epoch 60만 | 0.838 ± 0.011 | 0.962 ± 0.004 | 0.964 |
| A2 배치 64만 | 0.901 ± 0.010 | 0.950 ± 0.014 | 0.851 |
| A3 dropout 0.3만 | 0.866 ± 0.026 | 0.956 ± 0.029 | 0.893 |
| A4 weight decay 1e-4만 | 0.838 ± 0.014 | 0.962 ± 0.011 | 0.940 |
| E0 네 가지 모두 | 0.900 ± 0.009 | 0.920 ± 0.025 | 0.752 |
| B1 E0 설정 + 속도 (후처리 없음) | 0.926 ± 0.007 | 0.976 ± 0.007 | 0.964 |
| B2 B1 + 높이 보정 | 0.939 ± 0.004 | 0.976 ± 0.004 | 0.964 |
| 최종 B2 + 이동평균 | 0.944 ± 0.003 | 0.987 ± 0.004 | 0.973 |

- epoch(A1)과 weight decay(A4)는 영향이 없었습니다. A1은 베이스라인과 결과가 완전히 같았습니다.
- E0의 val 상승(0.838 -> 0.900)은 대부분 배치 64(A2)에서, 일부는 dropout(A3)에서 왔습니다. test 하락과 JumpingJack recall 하락(0.964 -> 0.752)도 배치 64와 dropout에서 왔고, 둘을 함께 썼을 때 가장 낮았습니다.
- 속도만 더해도(B1) E0 대비 test가 0.920 -> 0.976으로 올랐습니다. 속도가 있으면 높이 보정은 test에 차이가 없었고(B2) val만 0.013 올랐습니다. 이동평균은 속도와 함께 쓸 때 test가 0.976 -> 0.987로 소폭 올랐지만 영상 7개 기준의 차이라 확정하지 않습니다.
- 한계: JumpingJack test 윈도우는 seed당 67개뿐이고, 설정을 하나씩만 바꿨기 때문에 둘 이상의 상호작용은 따로 확인하지 못했습니다. 분리 실험의 학습 가중치는 저장소에 올리지 않았고 결과 json만 `results/abl_*.json`에 있습니다.

## 7. Analysis and limitations

### 7.1 실험 결과 해석

- **속도 특징의 효과가 가장 컸습니다.** xyz에서 xyz+vel로 바꾸자 MLP의 test 정확도가 0.960에서 0.987로, 오분류 윈도우가 1355개 중 54개에서 17개로 줄었습니다. LSTM/GRU도 같은 경향이고, LSTM(xyz)의 큰 seed 편차(±0.036–0.041)도 xyz+vel에서는 ±0.004–0.013으로 줄었습니다. 6.4의 분리 실험에서 높이 보정과 이동평균 없이 속도만 더해도 test가 0.920에서 0.976으로 올라, 속도의 효과가 확인되었습니다.
- **후처리가 없는(raw) 설정이 가장 낮았습니다.** 특히 test JumpingJack recall이 0.752로 다른 설정(0.93–0.95)보다 크게 낮았습니다. 높이 보정이 점프로 인한 수직 이동을 입력에 드러내기 때문일 수 있다는 가설이 있으나, 속도를 함께 쓰면 높이 보정의 test 효과가 없어(6.4의 B1, B2) 확정하지 못했습니다. target과 ma5의 차이는 편차 안이라 이동평균의 효과는 확인되지 않았습니다.
- **모델 간 차이는 작았습니다.** xyz+vel에서 MLP, LSTM, GRU의 val은 0.938–0.947로 편차와 비슷한 크기여서 우열을 가리기 어렵습니다. 가장 단순한 MLP를 최종 설정으로 선택했습니다. 이 결과는 이 데이터 규모(학습 영상 17개)와 설정에 한정됩니다.

### 7.2 영상별 실패 분석 (`scripts/analyze_failures.py`)

val/test 영상 13개를 영상별로 평가했습니다 (5 seed 평균, 영상 단위 예측은 13개 모두 정답). 결과는 `results/failure_*`에 있습니다 (영상별 표 csv, 틀린 구간 txt, 시간별 예측 timeline png).
아래 표는 최종 설정(ma5 + xyz+vel, MLP)에서 seed 평균 예측이 틀린 구간 중, 영상에서 해당 시간의 프레임을 직접 확인한 것입니다.

| 영상 (분할) | 틀린 구간 | 예측 | 프레임에서 확인한 내용 |
|---|---|---|---|
| JumpingJack_07 (val) | 0.0–2.5초 | ArmRaise | 가만히 서 있다가 약 2.5초부터 점프 시작 |
| JumpingJack_09 (test, 직접 촬영) | 0.0–1.5초 | ArmRaise | 가만히 서 있다가 약 1.5초부터 팔을 벌리기 시작 |
| ArmRaise_08 (val) | 20.5–22.5초 | Taekwondo | 운동 동작이 아니라 아령을 든 채 카메라를 보고 설명하는 장면 |
| Taekwondo_04 (val) | 8.5–10초, 15–16초 | ArmRaise | 품새 중 팔을 옆으로 뻗은 자세 |

- **데이터 쪽 원인으로 보이는 오류가 있습니다.** 영상 맨 앞의 정지 구간(JumpingJack_07, JumpingJack_09)과 설명 장면(ArmRaise_08)은 영상 단위 라벨이 그대로 붙지만 해당 동작이 아닙니다. 이 구간이 틀리는 것은 모델의 실패라기보다 윈도우 라벨이 정확하지 않은 문제에 가깝습니다. 영상 시작 0–1초의 오류는 Taekwondo_04, Taekwondo_05에서도 반복되는데, 프레임을 직접 확인하니 두 영상 모두 이 구간은 품새 동작 전에 차렷 자세로 서서 준비하는 장면입니다 (Taekwondo_04는 첫 0.5초가량 화면이 전환되며 시작합니다).
- **비슷한 자세 때문에 생긴 오류가 있습니다.** Taekwondo_04의 틀린 윈도우 3개(8.5, 9.0, 15.0초 시작)를 팔 각도로 비교했습니다 (`scripts/analyze_arm_angles.py`, 30프레임 윈도우 평균, 설명용 요약값이며 모델 입력은 아닙니다). 어깨에서 팔을 든 각도(상완과 몸통 아래 방향의 각)는 35–49°로 ArmRaise 윈도우 분포(중앙값 46°, 사분위 27–70°)의 한가운데(백분위 35–54%)에 있었고, 팔꿈치 각도는 124–127°로 ArmRaise 윈도우의 하위 3%(ArmRaise 중앙값 151°)이며 Taekwondo 중앙값(119°)에 가까웠습니다. 팔을 드는 정도는 ArmRaise와 구별되지 않으나 팔꿈치를 굽힌 정도는 Taekwondo 쪽이라, 모델이 팔을 드는 정도에 더 의존했다고 해석할 수 있습니다 (모델 내부를 확인한 것은 아니고, 윈도우 3개 기준입니다). 15.0초 윈도우는 팔 움직임이 거의 없는(외전각 변화폭 9.6°) 정지에 가까운 구간이었습니다.
- **틀린 윈도우 중 라벨 문제의 비중.** seed 평균 예측(앙상블)이 틀린 윈도우는 val 15/337, test 2/271로 17개이고, 이 중 9개(53%)가 위에서 확인한 정지·설명 구간입니다(JumpingJack_07 4개, ArmRaise_08 3개, JumpingJack_09 2개). 이 9개를 제외하면 추정 정확도는 val 0.955 → 0.976, test 0.993 → 1.000입니다. 오류 구성을 설명하기 위한 추정치이며 평가 영상을 정리하거나 모델 선택에 쓰지 않았습니다 (표의 5 seed 평균 val 0.944, test 0.987과는 집계 방식이 다릅니다).
- **확신도로는 오류를 일부만 가려낼 수 있습니다** (`scripts/analyze_confidence.py`, 앙상블 최대 확률). 맞은 윈도우의 확신도는 중앙값 0.994, 틀린 윈도우는 중앙값 0.882이며, 틀린 17개 중 7개만 확신도 0.7 미만이고 맞은 윈도우 591개 중 18개(3.0%)도 0.7 미만입니다. 틀린 윈도우 중 정지 구간(JumpingJack_07 0–2초, 확신도 0.99 이상)은 확신도가 높아서 걸러지지 않습니다. 임계값을 val/test에 맞춰 정한 것이 아니라 여러 값에서의 분포를 보인 것입니다.
- **속도 특징은 직접 촬영한 ArmRaise_09의 오류를 없앴습니다.** xyz 입력에서는 이 영상의 윈도우 정확도가 0.910이었고 9–15.5초 구간에서 JumpingJack으로 잘못 분류되었는데, xyz+vel에서는 1.000이었습니다. test 혼동행렬(xyz, MLP)의 ArmRaise → JumpingJack 22개가 이 영상 하나에서 나온 값과 일치합니다. 직접 촬영한 두 동작은 팔 동작이 같고 하체(점프, 다리 벌림)만 다르므로, 위치만으로는 구분이 어렵고 속도 정보가 도움이 되었을 가능성이 있습니다.
- **속도를 추가해도 남은 오류**는 ArmRaise_08의 설명 구간, JumpingJack_07의 정지 구간, Taekwondo_04의 일부 구간입니다. 앞의 둘은 위에서 본 것처럼 라벨 문제라서 입력 특징을 바꿔도 해결되지 않는다고 볼 수 있습니다.
- 데모(`JumpingJack_09`)의 표본 프레임에서도 영상 맨 처음이 Taekwondo(0.66)로 표시되는 것이 관찰되었고(seed 하나, 위 표의 앙상블에서는 ArmRaise), 같은 정지 구간에 해당합니다.

### 7.3 한계

- **평가 규모가 작습니다.** test 영상은 7개(Taekwondo 3, ArmRaise 2, JumpingJack 2)입니다. 영상 단위 정확도 1.000은 7개를 모두 맞혔다는 뜻이며 일반화 성능의 강한 근거는 아닙니다. 설정 비교는 윈도우 단위 정확도와 val 값을 함께 봐야 합니다. 5개 seed의 편차는 영상 구성에 따른 변동을 반영하지 않습니다.
- test 오류의 상당 부분이 직접 촬영한 영상(세션 C)에 집중되어 있어서, 모델 성능이 아니라 이 영상들의 영향이 크게 반영된 수치일 수 있습니다.
- JumpingJack test 영상 하나(`JumpingJack_10`)는 약 4초로 짧고(윈도우 7개), 학습 영상 하나(`JumpingJack_04`)는 점프 없이 팔만 움직이는 변형이어서 클래스 정의가 완전히 균일하지 않습니다.
- 직접 촬영 영상은 모두 정면에서 촬영했고, 복도 영상은 역광입니다(키포인트 검출률은 6개 영상 모두 100%였습니다). 실제로 다른 각도에서 촬영한 영상은 없어서, 다른 각도·체형은 7.4의 합성 실험으로만 확인했습니다.

### 7.4 다른 각도·체형·속도에서의 합성 로버스트니스 (`scripts/analyze_robustness.py`)

새 영상 없이, 저장된 val/test 키포인트를 변형해 최종 모델(ma5 + xyz+vel, MLP, 5 seed 평균)을 다시 평가했습니다. 변형은 p2와 같은 전처리 직전에 적용했고, 모델과 체크포인트는 바꾸지 않았습니다. 회전은 골격을 수직축 기준으로 돌린 것(다른 카메라 각도), 크기는 모든 좌표에 배수를 곱한 것(더 작거나 큰 체형), 속도는 같은 동작을 배속으로 본 것입니다.

| 조건 | val 윈도우 | val 영상 | test 윈도우 | test 영상 | test ArmRaise 재현율 | test JumpingJack 재현율 | test Taekwondo 재현율 |
|---|---|---|---|---|---|---|---|
| 원본 | 0.944 | 1.000 | 0.987 | 1.000 | 0.995 | 0.973 | 0.990 |
| 회전 30° | 0.710 | 0.767 | 0.818 | 0.743 | 1.000 | 0.316 | 0.973 |
| 회전 60° | 0.522 | 0.667 | 0.712 | 0.686 | 0.959 | 0.000 | 0.938 |
| 회전 90° | 0.379 | 0.400 | 0.478 | 0.429 | 0.131 | 0.000 | 0.948 |
| 크기 ×0.85 | 0.583 | 0.633 | 0.666 | 0.714 | 0.049 | 0.800 | 0.978 |
| 크기 ×1.15 | 0.702 | 0.800 | 0.730 | 0.857 | 1.000 | 0.484 | 0.694 |
| 속도 ×0.8 | 0.926 | 1.000 | 0.976 | 1.000 | 1.000 | 0.929 | 0.986 |
| 속도 ×1.25 | 0.951 | 1.000 | 0.991 | 1.000 | 0.984 | 0.981 | 1.000 |

- **속도 변화에는 강했습니다.** ×0.8과 ×1.25에서 test 윈도우 정확도는 0.976, 0.991이었습니다.
- **회전과 몸 크기에는 크게 약했습니다.** 회전 30°에서 test가 0.987에서 0.818로, 크기 ±15%에서 0.666, 0.730으로 떨어졌고 val도 같은 경향입니다. 회전하면 JumpingJack 재현율이 0.973에서 0.316(30°), 0.000(60°)으로, 크기 ×0.85에서는 ArmRaise 재현율이 0.995에서 0.049로 떨어졌습니다.
- **해석(가설).** 입력이 몸 크기와 방향을 정규화하지 않은 절대 좌표와 그 속도라서, 분포가 바뀌면 틀릴 가능성이 큽니다. JumpingJack의 다리 벌림은 정면에서 좌우 방향의 움직임이라 회전하면 입력에서 줄어들어 ArmRaise로 틀린다고 짐작하지만, 이 실험에서 예측 클래스까지는 확인하지 않았습니다.
- **한계.** 합성 실험입니다. 새 시점에서도 3D 키포인트가 정확히 추정된다고 가정하므로, 실제 측면·뒷모습에서 MediaPipe 자체가 흔들리는 효과는 들어 있지 않습니다. 모든 좌표에 같은 배수를 곱한 것이라 실제 사람의 체형 차이(팔다리 비율)와도 다릅니다.
- **개선 방안.** 어깨 폭 등으로 좌표를 정규화하고, 학습 때 회전·크기 증강을 넣어 같은 합성 평가로 비교합니다.

## 8. Reproduce (재실행 순서)

1. `pip install -r requirements.txt` (Python 3.9)
2. `p2_create_dataset.py`로 데이터셋 생성 (키포인트는 `data/raw_keypoints/`에 포함, 영상은 불필요)
3. `p3_train.py`로 학습 (seed 0–4, 결과는 `results/`, 가중치는 `checkpoints/`)
4. `p4_predict.py`로 새 영상 추론

비교 실험의 옵션 조합은 6.0과 6.1, 6.2의 표에 있는 설정(`--post`, `--feat`, `--model`)을 그대로 바꿔 실행하면 됩니다.

### 8.1 검증

저장소를 ZIP으로 새로 받아 위 순서(p2 → p3)대로 실행해 확인했습니다.

- 최종 설정: val 0.944 ± 0.003, test 0.987 ± 0.004 (5 seed 평균, 윈도우 정확도), 영상 단위 정확도 val/test 모두 1.000
- 베이스라인(6.0의 설정): val 0.838 ± 0.011, test 0.962 ± 0.004
- 데이터셋 윈도우 수: train 914 / val 337 / test 271 (영상 17 / 6 / 7개)
- 새 가상환경(Python 3.9.25)에서 `pip install -r requirements.txt`만 설치한 뒤 p2 → p3를 실행해 같은 결과(test 정확도 0.987, 1338/1355)를 얻었습니다. torch 2.8.0 등 requirements의 모든 패키지 import도 확인했습니다.
