#!/usr/bin/env bash
# One venv per depth model (their deps conflict); torch wheels are shared through uv's cache.
set -uo pipefail
export PATH=$HOME/.local/bin:$PATH
ROOT=$(cd "$(dirname "$0")/.." && pwd)
TP=$ROOT/third_party; mkdir -p $TP $ROOT/envs
clone() { [ -d $TP/$2 ] || git clone --depth 1 $1 $TP/$2; }
clone https://github.com/ByteDance-Seed/Depth-Anything-3 da3
clone https://github.com/lpiccinelli-eth/UniK3D unik3d
clone https://github.com/microsoft/MoGe moge
clone https://github.com/facebookresearch/map-anything mapanything

mk() {  # name, python, pip args...
  local n=$1 py=$2; shift 2
  echo "=== env $n"
  [ -d $ROOT/envs/$n ] || uv venv -q -p $py $ROOT/envs/$n
  VIRTUAL_ENV=$ROOT/envs/$n uv pip install -q --index-strategy unsafe-best-match \
    --extra-index-url https://download.pytorch.org/whl/cu126 "$@" -e $ROOT \
    && echo "OK $n" || echo "FAIL $n"
}
mk da3 3.11 torch torchvision -e $TP/da3
mk unik3d 3.11 torch torchvision -e $TP/unik3d
mk moge 3.11 torch torchvision -e $TP/moge
mk mapanything 3.11 torch torchvision -e $TP/mapanything
df -h ~ | tail -1
