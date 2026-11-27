#!/bin/bash
# usage: AGENT=N vm.sh 'python code' [exec-timeout] [wall-timeout]  -- run Python in this agent's Colab session
source "$(dirname "$0")/env.sh"
F=$(mktemp "${TMPDIR:-/tmp}/xsvm.XXXXXX")
printf '%s\n' "$1" > "$F"
# `colab exec` exits 0 even when the code raises (MASTER_SUMMARY), so fail on a traceback in the output.
OUT=$(timeout ${3:-600} $C exec -s $SESS -f "$F" --timeout ${2:-120} 2>&1); RC=$?
rm -f "$F"
echo "$OUT"
[ $RC -ne 0 ] && exit $RC
echo "$OUT" | grep -q -E "Traceback|Error:" && exit 1
exit 0
