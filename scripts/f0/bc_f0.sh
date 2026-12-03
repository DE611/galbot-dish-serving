#!/usr/bin/env bash
set -euo pipefail
set -o noclobber
cd "$(dirname "$0")/../.."
gpu=${1:?physical GPU 2 or 3}
mode=${2:?collect, train or eval}
out=${3:?experiment directory}
seed=${4:-}
launch=(bash scripts/on_gpu.sh "$gpu" .venv/bin/python -u)
common=(--task Galbot-Plate-F0-v0 --headless --arm_action tcp)
mkdir -p "$out"
case "$mode" in
  collect)
    case "$gpu" in
      2) split=train; count=256; seed=8201 ;;
      3) split=valid; count=64; seed=8202 ;;
      *) exit 2 ;;
    esac
    "${launch[@]}" tools/scripted_check.py "${common[@]}" --benchmark --seed "$seed" --num_envs "$count" \
      --phase_seconds 1.2 1.9 0.55 1.7 3.4 1.8 0.55 0.6 --save_demos "$out/demos_$split.pt" \
      > "$out/demos_$split.log" 2>&1
    ;;
  train)
    run="$out/bc_s${seed:?missing training seed}"
    mkdir "$run"
    "${launch[@]}" scripts/f0/train.py "${common[@]}" --reward potential --gamma 0.99 --seed "$seed" \
      --num_envs 256 --checkpoint_every 50 --max_iterations 300 --pinch_probability 0.5 \
      --pinch_starts runs/f0_distance600/near_mid.pt --init "runs/f0_action300/tcp_s$seed/training/model_init.pt" \
      --bc_demos "$out/demos_train.pt" "$out/demos_valid.pt" --log_dir "$run/training" > "$run/train.log" 2>&1
    ;;
  eval)
    run="$out/bc_s${seed:?missing training seed}"
    for n in 0 50 150 300; do
      model="$run/training/model_$((n-1)).pt"
      if [[ "$n" == 0 ]]; then model="$run/training/model_init.pt"; fi
      layouts=(10001)
      if [[ "$n" == 0 || "$n" == 300 ]]; then layouts+=(10002); fi
      for layout in "${layouts[@]}"; do
        "${launch[@]}" scripts/f0/play_compare.py "${common[@]}" --reward potential --gamma 0.99 --seed "$layout" \
          --trained "$model" --eval 256 --pinch_trace --output "$run/eval_${n}_$layout.json" \
          > "$run/eval_${n}_$layout.log" 2>&1
      done
    done
    ;;
  *) exit 2 ;;
esac
