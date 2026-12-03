#!/usr/bin/env bash
set -euo pipefail
set -o noclobber
cd "$(dirname "$0")/../.."
gpu=${1:?physical GPU 2 or 3}
out=${2:?new output directory}
case "$gpu" in
  2) arm=joint ;;
  3) arm=tcp ;;
  *) exit 2 ;;
esac
bank=runs/f0_distance600/near_mid.pt
[[ -r "$bank" ]]
mkdir -p "$out"
launch=(bash scripts/on_gpu.sh "$gpu" .venv/bin/python -u)
common=(--task Galbot-Plate-F0-v0 --headless --reward potential --gamma 0.99 --arm_action "$arm")
for seed in 41 42 43; do
  run="$out/${arm}_s$seed"
  mkdir "$run"
  echo "$(date -u +%FT%TZ) train $arm seed=$seed"
  "${launch[@]}" scripts/f0/train.py "${common[@]}" --num_envs 256 --seed "$seed" --max_iterations 300 \
    --checkpoint_every 50 --pinch_starts "$bank" --pinch_probability 0.5 \
    --log_dir "$run/training" > "$run/train.log" 2>&1
  for total in 0 50 150 300; do
    model="$run/training/model_$((total-1)).pt"
    if [[ "$total" == 0 ]]; then model="$run/training/model_init.pt"; fi
    eval_seeds=(10001)
    if [[ "$total" == 300 ]]; then eval_seeds+=(10002); fi
    for layout in "${eval_seeds[@]}"; do
      echo "$(date -u +%FT%TZ) eval $arm seed=$seed updates=$total layout=$layout"
      "${launch[@]}" scripts/f0/play_compare.py "${common[@]}" --eval 256 --seed "$layout" --pinch_trace \
        --trained "$model" --output "$run/eval_${total}_$layout.json" \
        > "$run/eval_${total}_$layout.log" 2>&1
    done
  done
done
echo "$(date -u +%FT%TZ) finished $arm"
