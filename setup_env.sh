#!/usr/bin/env bash
# One-time setup: conda env robostage (robosuite + RoboCasa at the commits this was built on)
# and the Alpamayo 2 Edge for Robotics checkout. Weights and kitchen assets: see README.
set -euo pipefail
source "${CONDA_BASE:-$HOME/miniconda3}/etc/profile.d/conda.sh"
conda env list | grep -q '^robostage ' || conda create -y -c conda-forge -n robostage python=3.11
conda activate robostage
mkdir -p "$(dirname "$0")/third_party" && cd "$(dirname "$0")/third_party"
clone() { [ -d "$2" ] || git clone "$1" "$2"; git -C "$2" checkout -q "$3"; }
clone https://github.com/ARISE-Initiative/robosuite.git robosuite 5ce6643
clone https://github.com/robocasa/robocasa.git robocasa 8471065
clone https://github.com/NVlabs/alpamayo2-edge-robotics.git alpamayo2-edge-robotics 45f828b
pip install -e robosuite -e robocasa
pip install onnxruntime==1.19.2 anthropic
pip install --no-deps -e ..                      # robostage itself: registers the built-in plugins
pip install --no-deps -e alpamayo2-edge-robotics/evaluation/VLN-CE
python -c "import robosuite, robocasa, mujoco, vlnce_eval, robostage; print('OK mujoco', mujoco.__version__)"  # robosuite at this commit has no __version__
