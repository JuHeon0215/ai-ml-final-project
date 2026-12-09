#!/usr/bin/env bash
# Second round: keep the body-size normalisation (it removed the size weakness at no accuracy cost) and handle the
# viewing direction by rotation augmentation instead of yaw normalisation (which lowered val accuracy). Run from the repo root.
set -e
cd "$(dirname "$0")/.."
run () {   # name, extra p2 args...
  name=$1; shift
  python scripts/p2_create_dataset.py --post ma5 --feat xyz+vel "$@" --out data/dataset/$name
  python scripts/p3_train.py --data data/dataset/$name --model mlp --name ${name}_mlp
  python scripts/analyze_robustness.py --prefix checkpoints/${name}_mlp
}
run ma5_xyzvel_scale_aug45 --norm scale --aug-copies 4 --aug-yaw 45 --aug-scale 0
run ma5_xyzvel_scale_aug90 --norm scale --aug-copies 4 --aug-yaw 90 --aug-scale 0
python scripts/summarize_extension.py
