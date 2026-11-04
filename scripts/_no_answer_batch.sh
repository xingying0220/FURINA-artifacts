#!/bin/bash
# 无答案分支批量（单进程循环，BGE 一次加载；峰时 08:30-23:00 进程内自动暂停）
LOG=/root/autodl-tmp/no_answer_batch.log
echo "[batch] start $(date)" >> $LOG
cd /root/autodl-tmp
nice -n 19 /root/autodl-tmp/envs/soup/bin/python scripts/run_zero_flow_v3.py \
  --in /root/autodl-tmp/no_accepted_eval_1000.jsonl \
  --outdir /root/autodl-tmp/no_answer_results \
  --peak_pause 1 >> $LOG 2>&1
echo "[batch] exited $(date)" >> $LOG
