#!/usr/bin/env bash
# Cut a clip from a bag on snorlax (no ROS, rosbags in a uv venv there) and pull it to gengar's /mnt/data.
#   scripts/snorlax_clip.sh list                       # recent recorder bags + durations
#   scripts/snorlax_clip.sh topics BAG                 # topics in a bag
#   scripts/snorlax_clip.sh cut BAG NAME START END [FPS]   # seconds from bag start; default 10 fps
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
R=snorlax
RDIR=mcf
sync_code() {
  rsync -a --exclude .git --exclude .venv --exclude '*.egg-info' --exclude envs --exclude third_party --exclude data \
    --exclude out "$HERE/" $R:$RDIR/
  ssh $R "cd $RDIR && (command -v uv >/dev/null || ls ~/.local/bin/uv >/dev/null) && PATH=\$HOME/.local/bin:\$PATH uv venv -q --allow-existing -p 3.10 .venv \
    && VIRTUAL_ENV=.venv PATH=\$HOME/.local/bin:\$PATH uv pip install -q rosbags numpy scipy pyyaml opencv-python-headless"
}
case "${1:-}" in
  list)
    ssh $R 'for d in $(ls -dt ~/rammp_bags/everything/*/ 2>/dev/null | head -15); do printf "%s  %s\n" "$(du -sh $d | cut -f1)" "$d"; done' ;;
  topics)
    sync_code; ssh $R "cd $RDIR && .venv/bin/python scripts/extract_bag.py '$2' --list" ;;
  cut)
    BAG=$2 NAME=$3 START=$4 END=$5 FPS=${6:-10}
    sync_code
    # latest gen_1_5 transforms (the only robot with the fisheyes) from rammp-deployments origin/dev
    RD=${RAMMP_DEPLOYMENTS:-$HOME/flatbot-support-workspace/rammp-deployments}
    git -C "$RD" fetch -q origin dev
    for f in cameras world; do
      git -C "$RD" show origin/dev:december_2026/config/robots/gen_1_5/transforms/$f.yaml > /tmp/mcf_$f.yaml
    done
    scp -q /tmp/mcf_cameras.yaml /tmp/mcf_world.yaml $R:/tmp/
    ssh $R "cd $RDIR && .venv/bin/python scripts/extract_bag.py '$BAG' /tmp/mcf_clip_$NAME --start $START --end $END \
        --fps $FPS --mounts /tmp/mcf_world.yaml --mounts /tmp/mcf_cameras.yaml \
      && tar -C /tmp -cf /tmp/mcf_clip_$NAME.tar mcf_clip_$NAME && du -sh /tmp/mcf_clip_$NAME.tar"
    # snorlax -> muk -> gengar (snorlax may not reach gengar directly)
    rsync -a --partial --info=progress2 $R:/tmp/mcf_clip_$NAME.tar /tmp/
    ssh desktop "mkdir -p /mnt/data/mcf/clips" && rsync -a --partial /tmp/mcf_clip_$NAME.tar desktop:/tmp/ \
      && ssh desktop "tar -C /mnt/data/mcf/clips -xf /tmp/mcf_clip_$NAME.tar && mv /mnt/data/mcf/clips/mcf_clip_$NAME /mnt/data/mcf/clips/$NAME && rm /tmp/mcf_clip_$NAME.tar"
    echo "clip at gengar:/mnt/data/mcf/clips/$NAME" ;;
  *) sed -n 2,5p "$0"; exit 1 ;;
esac
