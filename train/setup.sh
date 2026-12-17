#!/usr/bin/env bash
# The Ora environment on a CUDA machine: LeRobot at PR #5763's commit (with uv, Python 3.12) and the release weights.
# Usage: ORA=$HOME/ora bash setup.sh [url of a tar holding data/ and codec/]
set -euxo pipefail
export ORA=${ORA:-$HOME/ora}; mkdir -p $ORA
export HF_HOME=$ORA/hf UV_CACHE_DIR=$ORA/uv-cache
cd $ORA
command -v uv || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH=$HOME/.local/bin:$PATH
[ -n "${1:-}" ] && { curl -sfL "$1" -o ora_bundle.tar && tar xf ora_bundle.tar && rm ora_bundle.tar; } &
[ -d lerobot ] || git clone -q https://github.com/huggingface/lerobot.git
cd lerobot && git fetch -q origin pull/5763/head && git checkout -q f108a4ca16bc3085812de153309af2cdb0d50e0f
uv venv -q --python 3.12 .venv
uv pip install -q --python .venv/bin/python -e ".[training,ora,peft]" flash-linear-attention
.venv/bin/python -c "import torch; print('cuda', torch.cuda.is_available(), torch.cuda.device_count())"
.venv/bin/python -c "from huggingface_hub import snapshot_download as s; print(s('lerobot/ora'))"  # the hf CLI can fail to import
wait
ls $ORA
echo ORA_SETUP_DONE
