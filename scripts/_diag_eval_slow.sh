#!/bin/bash
BASE=/root/autodl-tmp
EVALPID=$(pgrep -f 'eval_student_pipeline.py --tag cv' | head -1)
echo "== mem/swap =="
free -g
echo "== io (vmstat 1 4) =="
vmstat 1 4
echo "== gpu full =="
nvidia-smi
echo "== eval thread states =="
ls /proc/$EVALPID/task | wc -l
for t in $(ls /proc/$EVALPID/task | head -8); do echo -n "tid $t: "; cat /proc/$EVALPID/task/$t/wchan 2>/dev/null; echo " ($(cat /proc/$EVALPID/task/$t/stat | awk '{print $3}'))"; done
echo "== eval fd count / open big files =="
ls /proc/$EVALPID/fd 2>/dev/null | wc -l
echo "== gpu procs =="
nvidia-smi --query-compute-apps=pid,used_memory --format=csv
echo "== sft gen gpu? =="
ls -l /proc/$(pgrep -f 'prepare_sft_data_t3' | head -1)/fd 2>/dev/null | grep -c nvidia
echo "== eval progress watch (30s) =="
a=$(wc -l < $BASE/ablation/student_cv_a4only.jsonl 2>/dev/null || echo 0)
sleep 30
b=$(wc -l < $BASE/ablation/student_cv_a4only.jsonl 2>/dev/null || echo 0)
echo "out lines: $a -> $b in 30s"
nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader
