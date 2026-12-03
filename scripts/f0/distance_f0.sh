#!/usr/bin/env bash
set -euo pipefail
set -o noclobber
cd "$(dirname "$0")/../.."
gpu=${1:?physical GPU 2 or 3}
out=${2:?new experiment directory}
case "$gpu" in
  2) variant=near; bank=runs/f0_continue/pinch_starts.pt ;;
  3) variant=near_mid; bank="$out/near_mid.pt" ;;
  *) exit 2 ;;
esac
launch=(bash scripts/on_gpu.sh "$gpu" .venv/bin/python -u)
common=(--task Galbot-Plate-F0-v0 --headless --reward potential --gamma 0.99)
mkdir -p "$out"
for seed in 41 42 43; do
  if [[ -e "$out/${variant}_s${seed}" ]]; then
    echo "Existing $variant results in $out. Select a new output directory." >&2
    exit 1
  fi
done
if [[ "$gpu" == 3 ]]; then
  if [[ -e "$out/mid.pt" || -e "$bank" ]]; then
    echo "Existing reset bank in $out. Select a new output directory." >&2
    exit 1
  fi
  "${launch[@]}" tools/scripted_check.py --task Galbot-Plate-F0-v0 --headless --num_envs 256 --seed 7123 \
    --intermediate_starts --save_pinch_starts "$out/mid.pt" > "$out/collection.log" 2>&1
  CUDA_VISIBLE_DEVICES='' .venv/bin/python - "$out" <<'PY'
import sys
from pathlib import Path
import torch

out = Path(sys.argv[1])
near = torch.load("runs/f0_continue/pinch_starts.pt", map_location="cpu")
mid = torch.load(out / "mid.pt", map_location="cpu")
if near["joint_names"] != mid["joint_names"]:
    raise ValueError("Bank joint names differ")
# Space selections evenly over measured distances when the filter rejects a pose.
n_near = len(near["joint_pos"])
distances = mid["rim_distance_m"]
mid_indices = distances.argsort()[torch.linspace(0, len(distances) - 1, n_near).round().long()]
bank = {"joint_names": near["joint_names"]}
for key in ("joint_pos", "plate_pose"):
    bank[key] = torch.cat((near[key], mid[key][mid_indices]))
torch.save(bank, out / "near_mid.pt")
print("Mid bank distance range (mm):", (distances.min() * 1000).item(),
      (distances.max() * 1000).item(), "unique:", mid_indices.unique().numel(), "entries:", n_near, flush=True)
PY
fi
for seed in 41 42 43; do
  run="$out/${variant}_s${seed}"
  mkdir -p "$run"
  prior="runs/f0_continue/mixed_s${seed}/updates_300/training/model_299.pt"
  echo "$(date -u +%FT%TZ) train $variant seed=$seed updates 301–600"
  "${launch[@]}" scripts/f0/train.py "${common[@]}" --num_envs 256 --seed "$seed" --resume "$prior" \
    --pinch_starts "$bank" --pinch_probability 0.5 --max_iterations 300 --checkpoint_every 50 \
    --log_dir "$run/training" > "$run/train.log" 2>&1
  for total in 350 400 450 500 550 600; do
    echo "$(date -u +%FT%TZ) eval $variant seed=$seed updates=$total"
    "${launch[@]}" scripts/f0/play_compare.py "${common[@]}" --eval 256 --seed 10001 --pinch_trace \
      --trained "$run/training/model_$((total-1)).pt" --output "$run/eval_$total.json" > "$run/eval_$total.log" 2>&1
  done
done
echo "$(date -u +%FT%TZ) finished $variant"
