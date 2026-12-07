#!/bin/bash
# Run INSIDE the container (needs your sudo there), once. Runs every stage of tools/queue.txt in order.
#   usage: tools/sim_queue.sh [queue file]
# Host side: tools/model_queue.sh [queue file]  (same file). A finished stage leaves datasets/<name>_loop/stage.finished
# and is skipped when the queue is started again, so a stopped queue can simply be restarted.
cd "$(dirname "$0")/.." || exit 1
Q=${1:-tools/queue.txt}
grep -v '^\s*#' "$Q" | grep -v '^\s*$' | while IFS='|' read -r name cfg gt policy envs; do
  name=$(echo $name); cfg=$(echo $cfg); gt=$(echo $gt)
  mark=datasets/${name}_loop
  [ -f "$mark/stage.finished" ] && { echo "[$(date +%T)] stage $name already finished, skipping"; continue; }
  mkdir -p "$mark"
  echo "[$(date +%T)] stage $name: configs $cfg, ground_truth=$gt"
  GT=$gt tools/sim_loop.sh "$cfg" "$mark" && touch "$mark/stage.finished"
done
echo "[$(date +%T)] queue finished"
