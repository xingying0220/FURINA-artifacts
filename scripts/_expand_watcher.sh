#!/bin/bash
# 扩样 watcher：等 router_e2e.log 出现 E2E_OK（只扫本观察器启动之后的行，防历史行误触发）
#   -> 冷却 300s 等 GPU 释放
#   -> eval_a5_generation.py 跑 300 题 C1/C2/C3/C4/C5 五稿生成（~17-19h GPU）
#   -> 行数守卫：records_expand300.jsonl 必须 300 行
#   -> eval_a5_gate.py 双口径（单分预注册口径 + D3 三维口径，API）
#   -> EXPAND_DONE / FATAL
LOG=/root/autodl-tmp/router_e2e.log
EXPLOG=/root/autodl-tmp/expand_run.log
PY=/root/autodl-tmp/envs/soup/bin/python
REC=/root/autodl-tmp/a5gen/records_expand300.jsonl
cd /root/autodl-tmp || exit 1

N0=$(wc -l < "$LOG" 2>/dev/null || echo 0)
echo "[expand] watcher started at $(date) baseline_line=$N0" >> "$EXPLOG"

WAITED=0
while true; do
  HIT=$(tail -n +"$((N0+1))" "$LOG" 2>/dev/null | grep -c E2E_OK)
  if [ "$HIT" -gt 0 ]; then
    echo "[expand] E2E_OK detected at $(date)" >> "$EXPLOG"
    break
  fi
  sleep 300
  WAITED=$((WAITED+300))
  if [ "$WAITED" -ge 345600 ]; then
    echo "[expand] FATAL: timeout 96h waiting E2E_OK at $(date)" >> "$EXPLOG"
    exit 1
  fi
done

echo "[expand] cooldown 300s for GPU release" >> "$EXPLOG"
sleep 300

echo "[expand] generation start at $(date)" >> "$EXPLOG"
$PY scripts/eval_a5_generation.py \
    --a5_val /root/autodl-tmp/a5gen/expand300_input.jsonl \
    --out "$REC" >> "$EXPLOG" 2>&1
rc=$?
if [ $rc -ne 0 ]; then
  echo "[expand] FATAL: generation rc=$rc at $(date)" >> "$EXPLOG"; exit 1
fi
N=$(wc -l < "$REC" 2>/dev/null || echo 0)
if [ "$N" -ne 300 ]; then
  echo "[expand] FATAL: records_expand300 lines=$N expect 300 at $(date)" >> "$EXPLOG"; exit 1
fi
echo "[expand] generation done (n=$N) at $(date)" >> "$EXPLOG"

echo "[expand] gates dual-protocol start at $(date)" >> "$EXPLOG"
$PY scripts/eval_a5_gate.py \
    --records "$REC" \
    --out /root/autodl-tmp/a5gen/gates_expand300.jsonl \
    --dims3_out /root/autodl-tmp/a5gen/gates_expand300_d3.jsonl \
    >> "$EXPLOG" 2>&1
rc=$?
if [ $rc -ne 0 ]; then
  echo "[expand] FATAL: gates rc=$rc at $(date)" >> "$EXPLOG"; exit 1
fi

echo "[expand] EXPAND_DONE at $(date)" >> "$EXPLOG"
