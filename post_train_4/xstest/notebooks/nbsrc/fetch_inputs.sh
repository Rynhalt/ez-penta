#!/bin/bash
# usage: AGENT=N fetch_inputs.sh  -- laptop side, for X4/X5: pull Drive xstest/inputs and every agent's out/ folders via this agent's VM
source "$(dirname "$0")/env.sh"
L=$("$(dirname "$0")/vm.sh" "import glob, os
D = '$DRV/xstest'
for f in sorted(glob.glob(D + '/inputs/*')): print('IN', os.path.basename(f))
for f in sorted(glob.glob(D + '/out/**/*', recursive=True)):
    if os.path.isfile(f): print('F', os.path.relpath(f, D + '/out'))" 120 300)
echo "$L" | grep '^IN' | while read _ f; do mkdir -p "$XS/inputs"; [ -f "$XS/inputs/$f" ] || $C download -s $SESS "$DRV/xstest/inputs/$f" "$XS/inputs/$f" >/dev/null; done
echo "$L" | grep '^F' | while read _ f; do mkdir -p "$XS/out/$(dirname "$f")"; [ -f "$XS/out/$f" ] || timeout 900 $C download -s $SESS "$DRV/xstest/out/$f" "$XS/out/$f" >/dev/null; done
echo "$L" | grep -c '^F' | xargs echo "files listed:"
