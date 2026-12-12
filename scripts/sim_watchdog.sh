#!/usr/bin/env bash
# Guard a sim capture on gengar: every 5 s log the editor's VRAM, total GPU memory and available RAM to LOG; if the
# editor holds > MAX_VRAM_MB or available RAM < MIN_RAM_GB, stop sim_capture.py and the Unreal editor (ours only).
#   scripts/sim_watchdog.sh [LOG] [MAX_VRAM_MB=12000] [MIN_RAM_GB=15]     (exits when no editor is running)
log=${1:-/mnt/data/mcf/sim/watchdog.log}; maxv=${2:-12000}; minr=${3:-15}
while pid=$(pgrep -u "$USER" -f 'Binaries/Linux/UnrealEditor .*Ramms.uproject' | head -1); [ -n "$pid" ]; do
  v=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits | awk -F', ' -v p="$pid" '$1==p{print $2}')
  g=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
  r=$(free -g | awk '/Mem:/{print $7}')
  echo "$(date +%T) editor_vram_mb=${v:-0} gpu_used_mb=$g ram_avail_gb=$r" >> "$log"
  if [ "${v:-0}" -gt "$maxv" ] || [ "$r" -lt "$minr" ]; then
    echo "$(date +%T) LIMIT HIT: stopping capture and editor" >> "$log"
    pkill -INT -u "$USER" -f 'scripts/sim_capture.py'; kill "$pid"; sleep 20; kill -9 "$pid" 2>/dev/null
    exit 1
  fi
  sleep 5
done
