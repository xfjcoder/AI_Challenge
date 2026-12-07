#!/bin/bash
# Run on the HOST, once, next to tools/sim_queue.sh in the container. Same queue file.
#   usage: tools/model_queue.sh [queue file]
# Starts tools/model_loop.sh for each stage; the model settings below are the ones used in the tests.
cd "$(dirname "$0")/.." || exit 1
Q=${1:-tools/queue.txt}
export AIC_YOLO_WEIGHTS=${AIC_YOLO_WEIGHTS:-$PWD/aic_example_policies/aic_example_policies/ros/port_pose.pt}
export AIC_SEARCH_PRESS_MM=${AIC_SEARCH_PRESS_MM:-8} AIC_SEARCH_KXY=${AIC_SEARCH_KXY:-500}
export AIC_SEARCH_PITCH_MM=${AIC_SEARCH_PITCH_MM:-0.5} AIC_SEARCH_SPEED_MMS=${AIC_SEARCH_SPEED_MMS:-3} AIC_SEARCH_YAW_DEG=${AIC_SEARCH_YAW_DEG:-5}
grep -v '^\s*#' "$Q" | grep -v '^\s*$' | while IFS='|' read -r name cfg gt policy envs; do
  name=$(echo $name); cfg=$(echo $cfg); gt=$(echo $gt); policy=$(echo $policy)
  mark=datasets/${name}_loop
  [ -f "$mark/stage.finished" ] && continue
  mkdir -p "$mark"
  # a stage is finished once every config has its .done marker
  echo "[$(date +%T)] stage $name: recorder, policy $policy"
  # with ground truth available, log the vision errors against it (the control never uses it)
  [ "$(echo $gt)" = true ] && export AIC_VISION_DEBUG_GT=1 || unset AIC_VISION_DEBUG_GT
  env $envs POLICY=$policy tools/model_loop.sh "$cfg" "$mark" "datasets/$name"
done
echo "[$(date +%T)] model queue finished"
