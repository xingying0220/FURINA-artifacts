#!/bin/bash
# 等到 02:50 (dev 评测已开始, CPU 空闲) 再跑 A5 数据准备
LOG=/root/autodl-tmp/a5_prep.log
TARGET=$(date -d "tomorrow 02:50" +%s)
NOW=$(date +%s)
SECS=$((TARGET - NOW))
echo "[a5sched] sleeping ${SECS}s until 02:50 $(date)" > /root/autodl-tmp/a5_sched.log
sleep $SECS
echo "[a5sched] woke up, starting A5 prep $(date)" >> /root/autodl-tmp/a5_sched.log
nice -n 10 /root/autodl-tmp/envs/soup/bin/python /root/autodl-tmp/scripts/prepare_sft_data_a5.py >> $LOG 2>&1
echo "[a5sched] A5 prep finished $(date)" >> /root/autodl-tmp/a5_sched.log
