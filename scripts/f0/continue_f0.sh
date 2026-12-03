#!/usr/bin/env bash
# One independent lane of the paired F0 continuation; launch once per GPU.
set -euo pipefail
cd "$(dirname "$0")/../.."
gpu=${1:?physical GPU number}
out=${2:?output directory containing pinch_starts.pt}
case "$gpu" in
  2) variant=default; reset_args=() ;;
  3) variant=mixed; reset_args=(--pinch_starts "$out/pinch_starts.pt" --pinch_probability 0.5) ;;
  *) exit 2 ;;
esac
launch=(bash scripts/on_gpu.sh "$gpu" .venv/bin/python -u)
common=(--task Galbot-Plate-F0-v0 --headless --reward potential --gamma 0.99)
for total in 100 300; do
  for seed in 41 42 43; do
    run="$out/${variant}_s${seed}"
    stage="$run/updates_$total"
    mkdir -p "$stage"
    if [[ $total == 100 ]]; then
      prior="runs/f0_pilot_50/potential_s$seed/training/model_49.pt"
      additional=50
    else
      prior="$run/updates_100/training/model_99.pt"
      additional=200
    fi
    echo "$(date -u +%FT%TZ) training $variant seed=$seed total=$total"
    "${launch[@]}" scripts/f0/train.py "${common[@]}" "${reset_args[@]}" --num_envs 256 --seed "$seed" \
      --resume "$prior" --max_iterations "$additional" --log_dir "$stage/training" > "$stage/train.log" 2>&1
    echo "$(date -u +%FT%TZ) evaluating $variant seed=$seed total=$total"
    "${launch[@]}" scripts/f0/play_compare.py "${common[@]}" --eval 256 --seed 10001 \
      --trained "$stage/training/model_$((total-1)).pt" --output "$stage/eval.json" > "$stage/eval.log" 2>&1
  done
done
echo "$(date -u +%FT%TZ) finished $variant"
