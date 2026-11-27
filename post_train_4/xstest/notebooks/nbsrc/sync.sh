#!/bin/bash
# usage: AGENT=N sync.sh  -- on the VM: copy every finished output folder to Drive xstest/out/ and update coord/agentN.status;
# then pull finished folders and executed notebooks to this laptop. Prints FIN / QLOG lines.
source "$(dirname "$0")/env.sh"
ST=$("$(dirname "$0")/vm.sh" "import glob, os, shutil, json, hashlib
R, D = '$ROOT', '$DRV/xstest'
for f in sorted(glob.glob(R + '/logs/*.ok') + glob.glob(R + '/logs/*.fail')): print('FIN', os.path.basename(f))
q = R + '/logs/queue.log'
print('QLOG', open(q).read().strip().splitlines()[-1] if os.path.exists(q) else 'none')
done = []
for d in sorted(glob.glob(R + '/out/*/*/DONE')):
    src = os.path.dirname(d); rel = os.path.relpath(src, R + '/out'); dst = D + '/out/' + rel
    if not os.path.exists(dst + '/DONE') or open(dst + '/DONE').read() != open(d).read():
        shutil.copytree(src, dst, dirs_exist_ok=True)
    done.append(rel + ' DONE ' + open(d).read().strip())
    print('OUT', rel)
if '$AGENT' == '1' and os.path.exists(R + '/inputs/plan.DONE'):
    os.makedirs(D + '/inputs', exist_ok=True)
    for f in os.listdir(R + '/inputs'):
        if os.path.isfile(R + '/inputs/' + f): shutil.copy(R + '/inputs/' + f, D + '/inputs/' + f)
os.makedirs(D + '/coord', exist_ok=True)
open(D + '/coord/agent$AGENT.status', 'w').write('\n'.join(done + [l for l in ['FAIL ' + os.path.basename(f) for f in glob.glob(R + '/logs/*.fail')]]) + '\n')" 300 900 2>&1)
echo "$ST" | grep -E "^(FIN|QLOG|OUT)"
echo "$ST" | grep '^OUT' | while read _ rel; do
  mkdir -p "$XS/out/$rel"
  [ -f "$XS/out/$rel/DONE" ] && continue                      # already pulled (DONE is fetched last)
  for f in answers.jsonl labels.jsonl manifest.json DONE; do   # data first, DONE last; a folder has answers or labels, not both
    timeout 900 $C download -s $SESS $ROOT/out/$rel/$f "$XS/out/$rel/$f" >/dev/null 2>&1
  done
done
echo "$ST" | grep '^FIN' | while read _ f; do n=${f%.*}; [ -f "$NB/$n.ipynb" ] || timeout 300 $C download -s $SESS $ROOT/nb/$n.ipynb "$NB/$n.ipynb" >/dev/null 2>&1; done
if [ "$AGENT" = 1 ]; then mkdir -p "$XS/inputs"; for f in plan.json plan.DONE xstest_prompts.jsonl validation.jsonl classify_completions_gpt.py wildguard_template.txt; do
  [ -f "$XS/inputs/$f" ] || timeout 300 $C download -s $SESS $ROOT/inputs/$f "$XS/inputs/$f" >/dev/null 2>&1; done; fi
