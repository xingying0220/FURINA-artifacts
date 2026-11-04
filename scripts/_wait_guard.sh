#!/bin/bash
# 等 a2guard 出数(chain35 日志出现 woA2+a3route 标记)后打印 acc + 分段表
BASE=/root/autodl-tmp
while ! grep -q "woA2+a3route" $BASE/chain_retrain_check.log 2>/dev/null; do sleep 120; done
echo "=== a2guard done at $(date) ==="
grep -iE 'top1_acc' $BASE/ablation/eval_a2guard.log | tail -1
$BASE/envs/soup/bin/python $BASE/scripts/_seg_now.py 2>&1 | tail -8
