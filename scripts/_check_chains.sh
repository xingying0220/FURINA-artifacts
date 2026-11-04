#!/bin/bash
BASE=/root/autodl-tmp
echo "===== chain processes ====="
ps -ef | grep -E '_chain_(cv_a4only|filtered)|prepare_sft|eval_student|train_qlora' | grep -v grep
echo
echo "===== chain script detachment (ppid/sess/tty) ====="
for p in $(pgrep -f '_chain_'); do
  ps -o pid,ppid,pgid,sess,tty,cmd -p $p
done
echo
echo "===== A1 adapters ====="
ls -la $BASE/adapters/ | grep -E 'A1_t3ret|A1_t3retc'
echo
echo "===== SFT gen progress ====="
tail -3 $BASE/logs/prepare_sft_t3retc.log 2>/dev/null
wc -l $BASE/sft_data_t3ret_correct/*_train.jsonl 2>/dev/null
echo
echo "===== a4only eval progress ====="
wc -l $BASE/ablation/student_cv_a4only.jsonl 2>/dev/null
tail -2 $BASE/ablation/eval_cv_a4only.log 2>/dev/null
echo
echo "===== train_qlora exists ====="
ls -la $BASE/scripts/train_qlora.py $BASE/scripts/eval_student_pipeline.py 2>/dev/null
echo
echo "===== GPU ====="
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
