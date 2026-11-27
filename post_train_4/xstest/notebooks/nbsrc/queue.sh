#!/bin/bash
# VM-side sequential runner (from hi_native nbsrc/queue.sh). usage: bash queue.sh /content/pt4xN
# Each line of queue.txt: NB OUT [papermill -p args]. Stops on the first failure or if ROOT/STOP exists.
ROOT=$1; cd $ROOT/nb
while read -r line; do
  [ -z "$line" ] && continue
  [ -f $ROOT/STOP ] && { echo "STOP $(date -u)" >> $ROOT/logs/queue.log; break; }
  eval set -- $line; NB=$1; OUT=$2; shift 2
  [ -f $ROOT/logs/$OUT.ok ] && continue
  echo "START $OUT $(date -u)" >> $ROOT/logs/queue.log
  papermill --log-output $NB.ipynb $OUT.ipynb -p WORK $ROOT "$@" > $ROOT/logs/$OUT.log 2>&1 && touch $ROOT/logs/$OUT.ok || { touch $ROOT/logs/$OUT.fail; echo "FAIL $OUT $(date -u)" >> $ROOT/logs/queue.log; break; }
  echo "END $OUT $(date -u)" >> $ROOT/logs/queue.log
done < $ROOT/queue.txt
echo "QUEUE DONE $(date -u)" >> $ROOT/logs/queue.log
