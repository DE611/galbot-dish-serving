#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ ! -x .venv/bin/python ]]; then
    python3.11 -m venv .venv
fi
source .venv/bin/activate
python -c 'import sys; sys.exit(0 if sys.version_info[:2] == (3, 11) else "Existing .venv must use Python 3.11")'
python -m pip install 'pip<26' 'setuptools<81' 'wheel==0.45.1' toml
lab=.venv/src/IsaacLab
revision=f4aa17f87e2e5db5484f0b5974918573e8918ce2
if [[ ! -d "$lab/.git" ]]; then
    git clone --filter=blob:none --no-checkout https://github.com/isaac-sim/IsaacLab.git "$lab"
fi
git -C "$lab" checkout --detach "$revision"
# Isaac Sim 5.1 pins FastAPI 0.115.7, which requires Starlette <0.46.
# This Lab pin is for livestreaming. The headless serving task uses no Starlette API.
sed -i 's/"starlette==0.49.1"/"starlette==0.45.3"/' "$lab/source/isaaclab/setup.py"
# LeRobot's policy code runs with Isaac's packaging 23 and NumPy 1.x.
# Its optional Rerun viewer needs NumPy 2. Keep that dependency in a viewer extra.
policy=.venv/src/lerobot-0.4.4
if [[ ! -d "$policy" ]]; then
    scratch=$(mktemp -d .venv/src/lerobot-build-XXXXXXXX)
    trap 'rm -rf -- "$scratch"' EXIT
    curl --fail --location --retry 3 --output "$scratch/source.tar.gz" \
        https://files.pythonhosted.org/packages/2d/b8/3278777bcc001e9c6ae35bab57638f036af6931d8630549cc66ea616b4d7/lerobot-0.4.4.tar.gz
    echo "50ad61441b1e1260010031406ca836a514af20ae1d2c0149892fe040380b1016  $scratch/source.tar.gz" | sha256sum --check
    tar -xzf "$scratch/source.tar.gz" -C "$scratch"
    patch -d "$scratch/lerobot-0.4.4" -p1 < scripts/patches/lerobot-0.4.4.patch
    mv "$scratch/lerobot-0.4.4" "$policy"
fi
python -m pip install --no-build-isolation -r requirements.txt
python -m pip check
