#!/usr/bin/env bash
set -euo pipefail
set -o noclobber
cd "$(dirname "$0")/../.."
gpu=${1:?physical GPU 2 or 3}
out=${2:?new output directory}
case "$gpu" in
  2) mode=adaptive; norm_args=() ;;
  3) mode=frozen; norm_args=(--freeze_actor_norm) ;;
  *) exit 2 ;;
esac
launch=(bash scripts/on_gpu.sh "$gpu" .venv/bin/python -u)
common=(--task Galbot-Plate-F0-v0 --headless --reward potential --gamma 0.99 --arm_action tcp)
mkdir -p "$out"
for seed in 41 42 43; do
  run="$out/${mode}_s$seed"
  mkdir "$run"
  echo "$(date -u +%FT%TZ) train $mode seed=$seed"
  "${launch[@]}" scripts/f0/train.py "${common[@]}" "${norm_args[@]}" --num_envs 256 --seed "$seed" \
    --init "runs/f0_bc300/bc_s$seed/training/model_init.pt" --max_iterations 50 --checkpoint_every 5 \
    --pinch_starts runs/f0_distance600/near_mid.pt --pinch_probability 0.5 --log_dir "$run/training" \
    > "$run/train.log" 2>&1
  for total in 5 10 25 50; do
    layouts=(10001)
    if [[ "$total" == 50 ]]; then layouts+=(10002); fi
    for layout in "${layouts[@]}"; do
      echo "$(date -u +%FT%TZ) eval $mode seed=$seed updates=$total layout=$layout"
      "${launch[@]}" scripts/f0/play_compare.py "${common[@]}" --eval 256 --seed "$layout" --pinch_trace \
        --trained "$run/training/model_$((total-1)).pt" --output "$run/eval_${total}_$layout.json" \
        > "$run/eval_${total}_$layout.log" 2>&1
    done
  done
done
echo "$(date -u +%FT%TZ) finished $mode"
