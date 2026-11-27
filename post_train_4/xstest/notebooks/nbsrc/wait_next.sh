#!/bin/bash
# usage: AGENT=N wait_next.sh K  -- wait until more than K queue items finished (or a failure / queue done), syncing every 4 minutes
D="$(dirname "$0")"
for i in $(seq 1 45); do
  out=$("$D/sync.sh" 2>&1)
  n=$(echo "$out" | grep -c '^FIN')
  if [ "$n" -gt "$1" ] || echo "$out" | grep -q -E "QUEUE DONE|\.fail|FAIL"; then echo "$out"; exit 0; fi
  sleep 240
done
echo "TIMEOUT"; echo "$out"
