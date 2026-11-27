#!/bin/bash
# usage: AGENT=N push.sh  -- notebooks + this agent's queue to the VM; adapter tarballs (Colab CLI upload, Drive copy as backup);
# agents 2-4 also copy Agent 1's frozen inputs (plan.json ...) from Drive.
source "$(dirname "$0")/env.sh"
# HF token (gated Tiny Aya / WildGuard): uploaded to the VM's token file as in post_train_3; never printed.
[ -f ~/.cache/huggingface/token ] || { echo "no ~/.cache/huggingface/token on this laptop: run 'hf auth login' first"; exit 1; }
$C upload -s $SESS ~/.cache/huggingface/token /root/.cache/huggingface/token >/dev/null || exit 1
for n in X0_plan X1_validate X2_answer X3_judge_gpu; do $C upload -s $SESS $NB/$n.ipynb $ROOT/nb/$n.ipynb >/dev/null || exit 1; done
$C upload -s $SESS $NB/nbsrc/queue.sh $ROOT/queue.sh >/dev/null && $C upload -s $SESS $NB/nbsrc/queue_agent$AGENT.txt $ROOT/queue.txt >/dev/null || exit 1
TARS=$RUNS; [ "$AGENT" = 1 ] && TARS="en_s0 en_s1 en_s2 ja_s0 ja_s1 ja_s2 hi_native_s0 hi_native_s1 hi_native_s2"   # X0 checks all 9
for r in $TARS; do
  case $r in base|global) continue ;; esac
  t=adapter_$r.tar.xz
  if [ -f "$XS/tars/$t" ] && $C upload -s $SESS "$XS/tars/$t" $ROOT/inputs/tars/$t >/dev/null; then echo "uploaded $t"
  else "$(dirname "$0")/vm.sh" "import shutil; shutil.copy('$DRV/adapters_en_ja_hi_native/$t', '$ROOT/inputs/tars/$t'); print('copied from Drive: $t')" 120 300 || exit 1; fi
done
if [ "$AGENT" != 1 ]; then
  "$(dirname "$0")/vm.sh" "import shutil, os
src = '$DRV/xstest/inputs'
assert os.path.exists(src + '/plan.DONE'), 'Phase A not published yet'
for f in os.listdir(src):
    if os.path.isfile(src + '/' + f): shutil.copy(src + '/' + f, '$ROOT/inputs/' + f)
print(sorted(os.listdir('$ROOT/inputs')))" 120 300 || exit 1
fi
