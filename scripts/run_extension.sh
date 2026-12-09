#!/usr/bin/env bash
# Extension experiments (after the final model was fixed): can body-size / facing-direction normalisation or
# rotation+scale augmentation remove the weakness found by analyze_robustness.py?  Run from the repo root.
# Each setting: p2 (dataset) -> p3 (MLP, 5 seeds, same hyper-parameters as the final model) -> synthetic robustness.
set -e
cd "$(dirname "$0")/.."
run () {   # name, extra p2 args...
  name=$1; shift
  python scripts/p2_create_dataset.py --post ma5 --feat xyz+vel "$@" --out data/dataset/$name
  python scripts/p3_train.py --data data/dataset/$name --model mlp --name ${name}_mlp
  python scripts/analyze_robustness.py --prefix checkpoints/${name}_mlp
}
run ma5_xyzvel_norm   --norm scale+yaw
run ma5_xyzvel_scale  --norm scale
run ma5_xyzvel_aug    --aug-copies 4 --aug-yaw 45 --aug-scale 0.2
python scripts/summarize_extension.py
