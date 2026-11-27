#!/bin/bash
# usage: AGENT=N start.sh  -- new A100 session, Drive mounted and checked (read + write), work folders created (PLAN §6: A100 only)
source "$(dirname "$0")/env.sh"
$C new -s $SESS --gpu A100 || exit 1
$C drivemount -s $SESS /content/drive || { echo "Drive mount failed: Drive backup / coordination unavailable"; exit 1; }
"$(dirname "$0")/vm.sh" "import os, torch
n = torch.cuda.get_device_name(0); print('GPU', n)
assert 'A100' in n, 'STOP: not an A100 (PLAN §6)'
assert os.path.isdir('$DRV/adapters_en_ja_hi_native'), 'STOP: Drive folder not found at $DRV (shared account? add a My Drive shortcut to ez-penta, see env.sh)'
for d in ['nb', 'logs', 'inputs/tars', 'out']: os.makedirs('$ROOT/' + d, exist_ok=True)
for d in ['xstest/inputs', 'xstest/coord', 'xstest/out']: os.makedirs('$DRV/' + d, exist_ok=True)
t = '$DRV/xstest/coord/.write_test_$AGENT'; open(t, 'w').write('ok'); os.remove(t)
print('drive ok (read + write):', '$DRV')" 120 300 || exit 1
