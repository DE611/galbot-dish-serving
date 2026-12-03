#!/usr/bin/env bash
# Usage: bash scripts/on_gpu.sh 2 python -u scripts/f0/train.py ...
set -eu
case "${1:-}" in
  2|3) gpu=$1 ;;
  *) echo "Select physical GPU 2 or 3." >&2; exit 2 ;;
esac
shift
if [ -n "${GALBOT_GPU_LAUNCHER:-}" ]; then
  # The host adapter validates the Vulkan UUID.
  exec "$GALBOT_GPU_LAUNCHER" "$gpu" "$@"
fi
# The study uses two slots. Containers number their visible GPUs locally.
case "$gpu" in
  2) gpu=${GALBOT_GPU_A:-2} ;;
  3) gpu=${GALBOT_GPU_B:-3} ;;
esac
uuid=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
bus=$(nvidia-smi -i "$gpu" --query-gpu=pci.bus_id --format=csv,noheader | tr '[:upper:]' '[:lower:]')
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$uuid"
bus=${bus: -12}
export DRI_PRIME="pci-${bus//[:.]/_}" MESA_VK_DEVICE_SELECT_FORCE_DEFAULT_DEVICE=1
export VK_INSTANCE_LAYERS=VK_LAYER_MESA_device_select
if ! summary=$(vulkaninfo --summary 2>&1); then
  printf '%s\n' "$summary" >&2
  exit 1
fi
mapfile -t devices < <(awk '/deviceUUID/ {print tolower($NF)}' <<< "$summary")
if [[ ${#devices[@]} != 1 || ${devices[0]:-} != "${uuid#GPU-}" ]]; then
  echo "Vulkan must expose only GPU $gpu ($uuid). Check the Mesa device-select layer." >&2
  exit 1
fi
printf 'GPU %s UUID %s\n' "$gpu" "$uuid" >&2
exec "$@"
