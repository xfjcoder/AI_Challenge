#!/bin/bash
# HOST. Waits for the running model queue to finish, installs the current policy files, then records
# tools/queue_night.txt (start tools/sim_queue.sh tools/queue_night.txt in the container afterwards).
# Writes datasets/runs/$(basename $Q .txt)_summary.txt at the end.
cd /home/cstu/AI_Challenge || exit 1
Q=${1:-tools/queue_night.txt}
echo "[$(date +%T)] waiting for the running queue"
while pgrep -f "bin/[m]odel_queue|tools/[m]odel_queue" >/dev/null; do sleep 20; done
echo "[$(date +%T)] installing policies"
SRC=aic_example_policies/aic_example_policies/ros; DST=$HOME/ws_aic/src/aic/aic_example_policies/aic_example_policies/ros
for f in ContactSearchPolicy.py VisionSearchPolicy.py vision_geometry.py DataCollectPolicy.py StereoCapturePolicy.py GraspCapturePolicy.py; do cp "$SRC/$f" "$DST/$f"; done
( cd ~/ws_aic/src/aic && pixi reinstall ros-kilted-aic-example-policies ) > datasets/overnight_install.log 2>&1
echo "[$(date +%T)] installed (exit $?), recorder starts"
WAIT_ENGINE=36000 tools/model_queue.sh "$Q"
names=$(grep -v '^\s*#' "$Q" | grep -v '^\s*$' | cut -d'|' -f1 | tr -d ' ' | tr '\n' ' ')
~/ws_aic/src/aic/.pixi/envs/default/bin/python tools/summarize_stages.py $names > datasets/runs/$(basename $Q .txt)_summary.txt 2>&1
echo "[$(date +%T)] overnight finished"
