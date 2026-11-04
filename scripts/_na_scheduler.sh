#!/bin/bash
# 等到 00:00 后运行无答案分支（DeepSeek 非峰时）
TARGET=$(date -d "tomorrow 00:00" +%s)
NOW=$(date +%s)
SECS=$((TARGET - NOW))
echo "[scheduler] sleeping ${SECS}s until midnight $(date)" > /root/autodl-tmp/no_answer_scheduler.log
sleep $SECS
echo "[scheduler] woke up $(date)" >> /root/autodl-tmp/no_answer_scheduler.log
bash /root/autodl-tmp/_no_answer_batch.sh >> /root/autodl-tmp/no_answer_scheduler.log 2>&1
