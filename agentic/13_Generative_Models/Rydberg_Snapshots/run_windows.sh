#!/bin/zsh
# Step 6b: retrain 3 seeds for each held-out window width, one width at a time
# (3 seeds side by side on MPS, about 8 min per width).
PY=~/anaconda3/bin/python3
for w in "$@"; do
  case $w in
    0.2) lo=0.5; hi=0.7;;
    1.0) lo=0.15; hi=1.15;;
    1.6) lo=-0.15; hi=1.45;;
  esac
  for s in 0 1 2; do
    $PY train.py --seed $s --epochs 40 --window $lo $hi --tag N15_w${w}_s$s > data/ckpt/N15_w${w}_s$s.out 2>&1 &
  done
  wait
  echo "width $w done $(date +%H:%M:%S)"
done
