#!/bin/bash
BASE=/root/autodl-tmp
echo "=== chain_recovery.log (last 8) ==="
tail -8 $BASE/chain_recovery.log
echo
echo "=== running eval/train processes ==="
ps aux | grep -E 'eval_student_pipeline|train_qlora' | grep -v grep | awk '{print $2, $11, $12, $13, $14, $15, $16, $17, $18, $19, $20}' | head -5
echo
echo "=== current eval log tail ==="
LOG=$(ls -t $BASE/ablation/eval_*.log 2>/dev/null | head -1)
echo "latest: $LOG"
tail -3 $LOG 2>/dev/null
echo
echo "=== watcher chains ==="
ps aux | grep -E '_chain_|_wait_' | grep -v grep | awk '{print $2, $11, $12}' | head -8
echo
echo "=== GPU ==="
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
echo
echo "=== 14B download ==="
tail -1 $BASE/dl_14b.log 2>/dev/null | cut -c1-120
grep -c DONE_DL_14B $BASE/dl_14b.log 2>/dev/null || true
