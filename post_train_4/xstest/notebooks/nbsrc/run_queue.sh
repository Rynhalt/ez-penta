#!/bin/bash
# usage: AGENT=N run_queue.sh  -- start the papermill queue in the background on the VM
source "$(dirname "$0")/env.sh"
"$(dirname "$0")/vm.sh" "import subprocess, importlib.util
if importlib.util.find_spec('papermill') is None: subprocess.run(['pip', 'install', '-q', 'papermill'], check=True)
subprocess.Popen(['bash', '$ROOT/queue.sh', '$ROOT'], stdout=open('$ROOT/logs/queue.out', 'a'), stderr=subprocess.STDOUT, start_new_session=True)
print('queue started')" 300 600
