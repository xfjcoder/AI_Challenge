#!/bin/bash
# Run on the HOST. For each queue file in tools/dispatch/ (same order as tools/sim_daemon.sh): installs the policy code,
# runs the recorder/model queue (tools/overnight.sh), writes datasets/runs/<file>_summary.txt, waits for new files.
cd "$(dirname "$0")/.." || exit 1
mkdir -p tools/dispatch datasets/dispatch_done
echo "[$(date +%T)] host daemon started"
while [ ! -f tools/dispatch/STOP ]; do
  next=""
  for f in $(ls tools/dispatch/*.txt 2>/dev/null | sort); do
    [ -f "datasets/dispatch_done/$(basename $f).host" ] || { next=$f; break; }
  done
  if [ -z "$next" ]; then sleep 30; continue; fi
  echo "[$(date +%T)] host daemon: queue file $next"
  tools/overnight.sh "$next" && touch "datasets/dispatch_done/$(basename $next).host"
done
echo "[$(date +%T)] host daemon stopped"
