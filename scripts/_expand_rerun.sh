#!/bin/bash
# 扩样重跑：C5 re.sub 模板崩溃修复后直接执行 生成→守卫→双口径闸门（E2E_OK 已发生，不再等待）
EXPLOG=/root/autodl-tmp/expand_run.log
PY=/root/autodl-tmp/envs/soup/bin/python
REC=/root/autodl-tmp/a4gen/records_expand300.jsonl
cd /root/autodl-tmp || exit 1

echo "[expand] rerun start (C5 sub fix) at $(date)" >> "$EXPLOG"
$PY scripts/eval_a5_generation.py \
    --a5_val /root/autodl-tmp/a4gen/expand300_input.jsonl \
    --out "$REC" >> "$EXPLOG" 2>&1
rc=$?
if [ $rc -ne 0 ]; then
  echo "[expand] FATAL: rerun generation rc=$rc at $(date)" >> "$EXPLOG"; exit 1
fi
N=$(wc -l < "$REC" 2>/dev/null || echo 0)
if [ "$N" -ne 300 ]; then
  echo "[expand] FATAL: records_expand300 lines=$N expect 300 at $(date)" >> "$EXPLOG"; exit 1
fi
echo "[expand] generation done (n=$N) at $(date)" >> "$EXPLOG"

echo "[expand] gates dual-protocol start at $(date)" >> "$EXPLOG"
$PY scripts/eval_a5_gate.py \
    --records "$REC" \
    --out /root/autodl-tmp/a4gen/gates_expand300.jsonl \
    --dims3_out /root/autodl-tmp/a4gen/gates_expand300_d3.jsonl \
    >> "$EXPLOG" 2>&1
rc=$?
if [ $rc -ne 0 ]; then
  echo "[expand] FATAL: gates rc=$rc at $(date)" >> "$EXPLOG"; exit 1
fi

echo "[expand] EXPAND_DONE at $(date)" >> "$EXPLOG"
