#!/bin/bash
LOG=/root/autodl-tmp/no_answer_batch.log
TARGET=$(date -d "20:00" +%s)
NOW=$(date +%s)
SECS=$((TARGET - NOW))
echo "[sched] waiting ${SECS}s until 20:00 $(date)" > /root/autodl-tmp/api_sched.log
sleep $SECS
echo "[sched] starting no_answer_batch at $(date)" >> /root/autodl-tmp/api_sched.log
cd /root/autodl-tmp && /root/autodl-tmp/envs/soup/bin/python scripts/run_zero_flow_v3.py --in no_accepted_eval_1000.jsonl --out no_answer_results --batch >> $LOG 2>&1
echo "[sched] finished at $(date)" >> /root/autodl-tmp/api_sched.log
