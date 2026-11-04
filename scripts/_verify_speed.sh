#!/bin/bash
BASE=/root/autodl-tmp
for i in 1 2 3 4; do
  echo "--- t+$((i*60))s ---"
  tail -c 400 $BASE/ablation/eval_cv_a4only.log | tr '\r' '\n' | tail -1
  nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader
  sleep 60
done
