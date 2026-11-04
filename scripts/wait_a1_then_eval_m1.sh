#!/bin/bash
# 守护：等 A1 训练结束 -> 释放 GPU -> 跑 M1 零样本基线评测
cd /root/autodl-tmp
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/root/autodl-tmp/envs/soup/bin/python
LOG=/root/autodl-tmp/runs/m1_baseline_daemon.log
A1_PID=19417

echo "[$(date)] daemon started, waiting for A1 pid=$A1_PID" | tee -a $LOG

# 轮询等待 A1 结束
while kill -0 $A1_PID 2>/dev/null; do
    sleep 30
done
echo "[$(date)] A1 process exited, waiting 30s for GPU release" | tee -a $LOG
sleep 30

# 确认 GPU 空闲
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader | tee -a $LOG

echo "[$(date)] starting M1 baseline eval (n=100)" | tee -a $LOG
$PY scripts/eval_m1_baseline.py --n 100 --seed 42 2>&1 | tee -a $LOG
echo "[$(date)] M1 baseline eval DONE" | tee -a $LOG
