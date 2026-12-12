#!/usr/bin/env bash
# One sim clip end to end on gengar, holding the shared GPU lock the whole time (the editor starves, and looks hung,
# when another GPU job saturates the card): fresh editor on the level's map + watchdog, capture, editor down.
#   ~/mcf_scratch/guard.sh --gpu scripts/sim_clip.sh MAP LOG sim_capture.py-ARGS...
set -u
map=$1; log=$2; shift 2
cd "$(dirname "$0")/.."
work=/mnt/data/mcf/sim; pidf=$work/editor.pid
scripts/sim_launch.sh "$map" > $work/stdout.log 2>&1 &
echo $! > $pidf
sleep 10
scripts/sim_watchdog.sh $work/watchdog.log 12000 15 > /dev/null 2>&1 &
printf 'import unreal as u\ned = u.get_editor_subsystem(u.UnrealEditorSubsystem)\nprint("EW", ed.get_editor_world().get_path_name())\n' > $work/status_probe.py
until timeout 60 python3 /mnt/data/ramms-sim/Scripts/editor_remote_exec.py --file $work/status_probe.py 2>/dev/null | grep -q "EW /Game"; do
  kill -0 "$(cat $pidf)" 2>/dev/null || { echo "editor died" > "$log"; exit 1; }
  sleep 10
done
sleep 30
echo "--- $(basename "$log")" >> $work/watchdog.log
envs/sim/bin/python scripts/sim_capture.py "$@" > "$log" 2>&1; rc=$?
p=$(cat $pidf); kill "$p" 2>/dev/null; sleep 20; kill -9 "$p" 2>/dev/null; rm -f $pidf
exit $rc
