#!/bin/bash
# Host side, runs while a queue runs: the engine writes a 1-2 GB bag per trial into ~/aic_results and nothing here
# reads them. Deletes bags newer than $1 (default: now, so older bags are never touched) and older than 60 min.
SINCE=${1:-$(date '+%Y-%m-%d %H:%M:%S')}
while true; do
  find "$HOME/aic_results" -maxdepth 1 -type d -name 'bag_*' -newermt "$SINCE" -mmin +60 -exec rm -rf {} + 2>/dev/null
  sleep 300
done
