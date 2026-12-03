#!/usr/bin/env bash
# Run from a completed F0 continuation. For near and hold, collect heldout.pt first.
set -euo pipefail
cd "$(dirname "$0")/../.."
gpu=${1:?physical GPU (2 or 3)}
mode=${2:?start condition (default, near or hold)}
out=${3:?output directory}
options=()
updates=(100 300)
variants=(default mixed)
case "$mode" in
  default) ;;
  near) options=(--pinch_starts "$out/heldout.pt") ;;
  hold) options=(--pinch_starts "$out/heldout.pt" --hold_pinch_arm); updates=(300); variants=(mixed) ;;
  *) exit 2 ;;
esac
mkdir -p "$out/$mode"
for total in "${updates[@]}"; do
  for seed in 41 42 43; do
    for variant in "${variants[@]}"; do
      checkpoint="runs/f0_continue/${variant}_s${seed}/updates_${total}/training/model_$((total-1)).pt"
      prefix="$out/$mode/${variant}_s${seed}_${total}"
      bash scripts/on_gpu.sh "$gpu" .venv/bin/python -u scripts/f0/play_compare.py \
        --task Galbot-Plate-F0-v0 --headless --eval 256 --seed 10001 --reward potential --gamma 0.99 \
        --pinch_trace "${options[@]}" --trained "$checkpoint" --output "$prefix.json" > "$prefix.log" 2>&1
    done
  done
done
