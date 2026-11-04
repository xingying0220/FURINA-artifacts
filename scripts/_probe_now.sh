#!/bin/bash
BASE=/root/autodl-tmp
echo "=== DATE ==="
date
echo "=== DL_14B (tail) ==="
tail -6 $BASE/dl_14b.log 2>/dev/null || echo "no dl_14b.log"
echo "=== model dirs ==="
ls -d $BASE/models/*/ 2>/dev/null
du -sh $BASE/models/Qwen3-14B 2>/dev/null
du -sh $BASE/models/Qwen3-14B-AWQ 2>/dev/null
echo "=== disk ==="
df -h $BASE | tail -1
echo "=== GPU ==="
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
echo "=== running eval procs ==="
ps aux | grep -E 'eval_student_pipeline|train_qlora|snapshot_download' | grep -v grep
echo "=== chain_recovery.log (tail 25) ==="
tail -25 $BASE/chain_recovery.log 2>/dev/null || echo "no chain_recovery.log"
echo "=== woA2 result file ==="
ls -la $BASE/ablation/student_woA2.jsonl 2>/dev/null || echo "no woA2 out"
echo "=== eval_woA2.log top1 ==="
grep -iE 'top1_acc|RESULT' $BASE/ablation/eval_woA2.log 2>/dev/null | tail -3 || echo "no eval_woA2.log"
