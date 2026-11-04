#!/bin/bash
# GPU 冒烟观察器：等 chain_final.log 全链裸 DONE 后冷却 300s，自动跑 6 条混合记录冒烟
# 守卫：本次启动标记之后的 FATAL 即中止；96h 超时；产物写 SMOKE_OK / SMOKE_FAIL
LOG=/root/autodl-tmp/router_smoke.log
CF=/root/autodl-tmp/chain_final.log
PY=/root/autodl-tmp/envs/soup/bin/python
echo "[rsmoke] watcher started at $(date)" >> $LOG
start=$(grep -n 'watcher started' $CF | tail -1 | cut -d: -f1)
for i in $(seq 1 1152); do
  sleep 300
  seg=$(tail -n +${start:-1} $CF)
  if echo "$seg" | grep -q 'FATAL'; then
    echo "[rsmoke] chain FATAL, abort at $(date)" >> $LOG
    exit 1
  fi
  if echo "$seg" | grep -q '^DONE$'; then
    echo "[rsmoke] chain DONE at $(date), cooldown 300s for GPU release" >> $LOG
    sleep 300
    if $PY /root/autodl-tmp/scripts/unified_router.py \
        --payloads /root/autodl-tmp/router_smoke_input.jsonl \
        --out /root/autodl-tmp/router_smoke_output.jsonl --n 6 >> $LOG 2>&1; then
      echo "[rsmoke] SMOKE_OK at $(date)" >> $LOG
    else
      echo "[rsmoke] SMOKE_FAIL at $(date)" >> $LOG
    fi
    exit 0
  fi
done
echo "[rsmoke] TIMEOUT 96h at $(date)" >> $LOG
