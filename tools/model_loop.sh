#!/bin/bash
# Run on the HOST (outside the container), after tools/sim_loop.sh has started.
#   usage: tools/model_loop.sh <config_dir> <marker_dir> [dataset_dir]
# For each config: wait until the engine asks for aic_model, run DataCollectPolicy
# until the engine finishes, then kill the model. The model is never killed before
# the engine reports its score.
CFG_DIR=$(realpath "$1"); MARK=$(realpath -m "$2")
export AIC_DATASET_DIR=$(realpath -m "${3:-$HOME/AI_Challenge/datasets/collected}")
WS=${AIC_WS:-$HOME/ws_aic/src/aic}
WAIT_ENGINE=${WAIT_ENGINE:-900}; CYCLE_TIMEOUT=${CYCLE_TIMEOUT:-2500}

for cfg in "$CFG_DIR"/cfg_*.yaml; do
  tag=$(basename "$cfg" .yaml); log="$MARK/$tag.sim.log"
  (( 10#${tag#cfg_} < ${START:-0} )) && continue   # resume: same START as sim_loop.sh
  echo "[$(date +%T)] $tag: waiting for engine"
  start=$SECONDS
  until [ -f "$log" ] && grep -q "No node with name 'aic_model'" "$log"; do
    (( SECONDS - start > WAIT_ENGINE )) && { echo "$tag: engine never asked for the model, stopping"; exit 1; }
    sleep 2
  done
  echo "[$(date +%T)] $tag: starting aic_model"
  # setsid makes the model its own process group so one kill takes the pixi children too
  cd "$WS" || exit 1
  AIC_RUN_TAG=$tag setsid pixi run ros2 run aic_model aic_model --ros-args \
      -p use_sim_time:=true -p policy:=aic_example_policies.ros.DataCollectPolicy \
      > "$MARK/$tag.model.log" 2>&1 &
  echo $! > "$MARK/model.pid"
  cd - >/dev/null
  start=$SECONDS
  until [ -f "$MARK/$tag.done" ]; do
    (( SECONDS - start > CYCLE_TIMEOUT )) && { echo "$tag: timeout"; break; }
    sleep 3
  done
  pid=$(cat "$MARK/model.pid")
  kill -TERM -- "-$pid" 2>/dev/null; sleep 3; kill -KILL -- "-$pid" 2>/dev/null
  echo "[$(date +%T)] $tag: done ($(grep "^$tag," "$MARK/results.csv" 2>/dev/null))"
done
