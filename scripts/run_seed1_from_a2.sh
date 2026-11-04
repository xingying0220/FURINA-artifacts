#!/bin/bash
# Seed1 从 A2 继续串行训练（A1 已完成）
cd /root/autodl-tmp
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/root/autodl-tmp/envs/soup/bin/python

for AGENT in A2 A3 A4; do
  echo "=== Starting $AGENT at $(date) ==="
  $PY scripts/train_qlora.py --agent $AGENT --seed 42 --epochs 1 --max_length 1536 > runs/${AGENT}_seed42.log 2>&1
  RC=$?
  echo "=== Finished $AGENT at $(date) exit=$RC ==="
  if [ $RC -ne 0 ]; then
    echo "ABORT: $AGENT failed with exit=$RC"
    exit $RC
  fi
done
echo "ALL_A2_A4_DONE"
