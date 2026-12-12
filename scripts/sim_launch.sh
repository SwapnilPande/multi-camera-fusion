#!/usr/bin/env bash
# Start the RAMMS editor offscreen on gengar (no PIE), Python Remote Execution on, for scripts/sim_capture.py.
#   scripts/sim_launch.sh [LEVEL]      log: /mnt/data/mcf/sim/editor.log
# Reuses the shared DDC of earlier runs on this machine (ws0-launch.sh) so shaders are warm.
set -euo pipefail
level="${1:-/Game/Maps/Gen/Map_Gen_Indoor}"
work=/mnt/data/mcf/sim
mkdir -p "$work"
export XDG_CACHE_HOME=/mnt/data/cache/xdg XDG_CONFIG_HOME=/mnt/data/cache/config XDG_DATA_HOME=/mnt/data/cache/data
export TMPDIR=/mnt/data/cache/tmp
exec env UE-LocalDataCachePath=/mnt/data/cache/ddc-local UE-SharedDataCachePath=/mnt/data/cache/ddc-shared \
    /mnt/data/ue58/Engine/Binaries/Linux/UnrealEditor /mnt/data/ramms-sim/Ramms.uproject "$level" \
    -RenderOffscreen -vulkan -unattended -nosplash -NoSound -NoTraceServer -NoCrashReports \
    -RammsPhysics=MuJoCo -stdout -FullStdOutLogOutput "-ExecCmds=t.MaxFPS 30" \
    "-LogCmds=LogAnimation Error,LogPoseSearch Error" \
    -NoZenAutoLaunch -DDC=NoZenLocalFallback -LocalDataCachePath=/mnt/data/cache/ddc-local \
    -SharedDataCachePath=/mnt/data/cache/ddc-shared "-ABSLOG=$work/editor.log"
