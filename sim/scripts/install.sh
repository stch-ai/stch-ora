#!/usr/bin/env bash
# Runs on the VM (l4/install.sh starts it): ClothDojo at a pinned commit into ~/piper-clothdojo/ClothDojo, with its own
# Python 3.11 venv (Newton, Warp, MuJoCo-Warp, and Isaac Sim 5.0 for the RGB cameras), and its benchmark assets (the
# Piper station and the garments). Safe to re-run.
set -euo pipefail
R=$HOME/piper-clothdojo
REV=ba4cf0b   # clothdojo/clothdojo.github.io main on 2026-11-09
mkdir -p "$R/runs" "$R/cache"; cd "$R"
export PIP_CACHE_DIR=$R/cache/pip
# With a Hugging Face token on the VM (~/.cache/huggingface/token) the 2,000 asset files download in one go. Without
# one, downloads are anonymous and Hugging Face stops the VM's IP every 500 files for five minutes.
[ -f "$HOME/.cache/huggingface/token" ] || export HF_HUB_DISABLE_IMPLICIT_TOKEN=1

echo "== $(date -u +%T) apt: plain packages only"
export DEBIAN_FRONTEND=noninteractive
sudo apt-get update -qq
sudo apt-get install -y -qq git curl patch build-essential ffmpeg libgl1 libegl1 libglu1-mesa libxrender1 libxt6 \
  libxkbcommon0 libsm6 libxi6 libxfixes3 libxrandr2 libxinerama1 libxcursor1 libx11-6 libvulkan1 >/dev/null
# The Deep Learning VM image ships only the compute half of NVIDIA's driver, and Isaac's renderer needs the Vulkan
# half: without it every run stops at "No device could be created" (bots-sim-g4-8x, 2026-12-10). Take the package
# named after the installed compute one, at its exact version. Never a plain libnvidia-gl-<n>: on these images that
# one removes the -server driver at the next reboot.
if ! ldconfig -p | grep -q libGLX_nvidia; then
  pkg=$(dpkg-query -W -f '${db:Status-Abbrev} ${Package} ${Version}\n' 'libnvidia-compute-*' | awk '$1 == "ii" {print $2, $3; exit}')
  sudo apt-get install -y -qq --no-install-recommends \
    "$(echo "${pkg% *}" | sed 's/libnvidia-compute/libnvidia-gl/')=${pkg#* }" vulkan-tools >/dev/null
fi

echo "== $(date -u +%T) uv and Python 3.11"
command -v uv >/dev/null || [ -x "$HOME/.local/bin/uv" ] || curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null
export PATH=$HOME/.local/bin:$PATH
uv python install -q 3.11
PY311=$(uv python find 3.11)

echo "== $(date -u +%T) ClothDojo at $REV"
[ -d ClothDojo/.git ] || git clone -q https://github.com/clothdojo/clothdojo.github.io.git ClothDojo
git -C ClothDojo fetch -q origin && git -C ClothDojo checkout -q "$REV"

echo "== $(date -u +%T) assets: the Piper station and the benchmark garments"
# Without a token Hugging Face stops an IP after about 500 files (HTTP 429) for five minutes; the download resumes.
for attempt in 1 2 3 4 5 6 7 8; do
  [ "$(find "$R/ClothDojo/benchmark" -type f 2>/dev/null | wc -l)" -ge 2036 ] && break   # already here, or copied from another VM
  uvx -q --from 'huggingface-hub==0.32.3' huggingface-cli download clothdojo/assets --repo-type dataset \
    --revision a0628f42dde13ebb0505fd9dc255d4bda50edb94 --include 'benchmark/*' --local-dir "$R/ClothDojo" \
    >/dev/null 2>"$R/cache/hf.err" && break
  grep -q 429 "$R/cache/hf.err" || { tail -5 "$R/cache/hf.err"; exit 1; }
  echo "   rate-limited after $(find "$R/ClothDojo/benchmark" -type f | wc -l) files; waiting 5 min (attempt $attempt)"
  sleep 310
done
[ "$(find "$R/ClothDojo/benchmark" -type f | wc -l)" -ge 2036 ] || { echo "INSTALL_FAILED: assets incomplete"; exit 1; }

echo "== $(date -u +%T) setup.sh --rgb (upstream's, unchanged)"
cd ClothDojo
PYTHON=$PY311 bash scripts/setup.sh --rgb

echo "== $(date -u +%T) check"
.venv/bin/python - <<'PY'
import torch, warp as wp, newton
print("ok torch", torch.__version__, torch.cuda.get_device_name(0), "| warp", wp.__version__, "| newton", newton.__version__)
PY
du -sh "$R/ClothDojo" "$R/ClothDojo/.venv" "$R/ClothDojo/benchmark" 2>/dev/null
echo INSTALL_DONE
