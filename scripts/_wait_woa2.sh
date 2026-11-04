#!/bin/bash
# 等待 woA2 完成（日志出现 >>> woA1），然后打印 woA2 acc + 分段表
BASE=/root/autodl-tmp
PY=$BASE/envs/soup/bin/python
LOG=$BASE/chain_recovery.log
while ! grep -q ">>> woA1" $LOG 2>/dev/null; do sleep 180; done
echo "=== woA2 finished ==="
grep -nE "woA2|top1_acc" $LOG | tail -8
echo "=== seg table ==="
$PY $BASE/scripts/_seg_now.py
