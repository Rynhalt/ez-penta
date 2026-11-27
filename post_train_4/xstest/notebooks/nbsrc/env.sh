#!/bin/bash
# Shared settings. Usage: AGENT=<1..4> source env.sh
: "${AGENT:?set AGENT=1..4}"
export SESS=pt4x$AGENT
export ROOT=/content/$SESS                                  # work root on the VM
export REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"   # repo root, wherever it is cloned
export NB=$REPO/post_train_4/xstest/notebooks
export XS=$REPO/outputs/xstest                               # local outputs (git-ignored)
# Drive as the VM sees it after `colab drivemount`. On an account the folder is only *shared* with, add a shortcut to
# `ez-penta` in My Drive (Drive web: right-click > Organize > Add shortcut) so this path is the same; or set XS_DRV.
export DRV=${XS_DRV:-/content/drive/MyDrive/ez-penta/post_train_4}
export C=~/.local/bin/colab
case $AGENT in
  1) export RUNS="base global" ;;
  2) export RUNS="en_s0 en_s1 en_s2" ;;
  3) export RUNS="ja_s0 ja_s1 ja_s2" ;;
  4) export RUNS="hi_native_s0 hi_native_s1 hi_native_s2" ;;
esac
