#!/bin/bash
# Run INSIDE the aic_eval container: one fresh sim + engine per config, restarted each time.
#   usage: [START=<index>] tools/sim_loop.sh <config_dir> <marker_dir>
# Start this first, then tools/model_loop.sh on the host. Ctrl-C stops the loop.
# START skips configs before cfg_<START> and keeps the existing marker dir (resume).
CFG_DIR=$(realpath "$1"); MARK=$(realpath -m "$2")
mkdir -p "$MARK"
[ -z "$START" ] && rm -rf "${MARK:?}"/*
CYCLE_TIMEOUT=${CYCLE_TIMEOUT:-2400}   # seconds allowed for one 3-trial run

# Everything the sim launches lives under /opt/ros/kilted or /ws_aic. Kill all of it:
# ros2 launch leaves ros_gz_container and rviz2 behind when interrupted, and stale
# bridge nodes from the previous cycle corrupt the next sim. The distrobox shares the
# host PID namespace, so keep these patterns specific (the host pixi env is not matched).
sim_procs() { pgrep -f "/opt/ros/kilted/|/ws_aic/install/|[g]z sim"; }
stop_sim() {
  pkill -INT -f "[a]ic_gz_bringup" 2>/dev/null
  for _ in $(seq 15); do pgrep -f "[a]ic_gz_bringup" >/dev/null || break; sleep 1; done
  for _ in 1 2 3; do
    pkill -9 -f "/opt/ros/kilted/|/ws_aic/install/|[g]z sim" 2>/dev/null
    sleep 2; sim_procs >/dev/null || break
  done
  sim_procs >/dev/null && echo "WARNING: sim processes still alive: $(sim_procs | tr '\n' ' ')"
  sleep 3
}
trap 'stop_sim; exit 130' INT TERM

stop_sim   # clean slate: remove leftovers from any earlier run
for cfg in "$CFG_DIR"/cfg_*.yaml; do
  tag=$(basename "$cfg" .yaml); idx=$((10#${tag#cfg_}))
  (( idx < ${START:-0} )) && continue
  log="$MARK/$tag.sim.log"
  rm -f "$MARK/$tag".done "$MARK/$tag".timeout
  echo "[$(date +%T)] $tag: starting sim"
  /entrypoint.sh ground_truth:=${GT:-true} start_aic_engine:=true \
      aic_engine_config_file:="$cfg" model_discovery_timeout_seconds:=300 > "$log" 2>&1 &
  start=$SECONDS
  # the engine exits by itself after its last trial
  until grep -qE "\[aic_engine-[0-9]+\]: process has (finished|died)" "$log"; do
    (( SECONDS - start > CYCLE_TIMEOUT )) && { echo "[$(date +%T)] $tag: TIMEOUT"; echo timeout > "$MARK/$tag.timeout"; break; }
    sleep 3
  done
  sleep 3
  total=$(grep -o "Total Score: [0-9.]*" "$log" | tail -1 | awk '{print $3}')
  grep -A200 "Complete Scoring Results" "$log" \
    | sed -e 's/\x1b\[[0-9;]*m//g' -e 's/^\[aic_engine-[0-9]*\] \[[A-Z]*\] \[[0-9.]*\] \[aic_engine\]: //' > "$MARK/$tag.score.txt"
  echo "$tag,${total:-NA}" >> "$MARK/results.csv"
  echo "[$(date +%T)] $tag: score ${total:-NA}"
  touch "$MARK/$tag.done"
  stop_sim
done
echo "all configs done"
