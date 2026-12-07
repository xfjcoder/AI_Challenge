#!/bin/bash
# Run INSIDE the container (needs your sudo there), ONCE. Then it runs every queue file that appears in
# tools/dispatch/ (sorted by file name), one after another, and waits for new ones. Stop: create tools/dispatch/STOP
# (it ends after the current queue file), or Ctrl-C. Same sudo session as sim_queue.sh; no change of permissions.
# Host side: tools/host_daemon.sh walks the same directory in the same order.
cd "$(dirname "$0")/.." || exit 1
mkdir -p tools/dispatch datasets/dispatch_done
echo "[$(date +%T)] sim daemon started"
while [ ! -f tools/dispatch/STOP ]; do
  next=""
  for f in $(ls tools/dispatch/*.txt 2>/dev/null | sort); do
    [ -f "datasets/dispatch_done/$(basename $f).sim" ] || { next=$f; break; }
  done
  if [ -z "$next" ]; then sleep 30; continue; fi
  echo "[$(date +%T)] sim daemon: queue file $next"
  tools/sim_queue.sh "$next" && touch "datasets/dispatch_done/$(basename $next).sim"
done
echo "[$(date +%T)] sim daemon stopped"
