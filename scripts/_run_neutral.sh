#!/bin/bash
# 启动 C2 中性格式判官复核（纯 API，无需 GPU）
set -u
cd /root/autodl-tmp || exit 1
mkdir -p logs
PY=/root/autodl-tmp/envs/soup/bin/python
nohup "$PY" scripts/eval_neutral_notes.py --workers 8 > logs/neutral_notes.log 2>&1 &
echo $! > logs/neutral_notes.pid
sleep 15
tail -3 logs/neutral_notes.log
echo "pid=$(cat logs/neutral_notes.pid)"
