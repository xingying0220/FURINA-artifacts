#!/bin/bash
# 健康检查: chain35 进度 + watcher 存活 + GPU + 错误扫描
BASE=/root/autodl-tmp
echo "=== time ==="
date "+%H:%M"
echo "=== chain35 log ==="
tail -10 $BASE/chain_retrain_check.log
echo "=== a3route progress ==="
tail -c 1500 $BASE/ablation/eval_a3route.log 2>/dev/null | tr "\r" "\n" | tail -2
echo "=== watchers ==="
ps aux | grep -E "_chain_a4only|_chain_a2probe_v2|_chain_a5_last|eval_student|_chain_retrain" | grep -v grep | awk '{print $2, $11, $12, $13}'
echo "=== gpu ==="
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
echo "=== recent errors ==="
grep -icE "traceback|CUDA error|OutOfMemory" $BASE/ablation/eval_a3route.log 2>/dev/null
echo "=== disk ==="
df -h /root/autodl-tmp | tail -1
