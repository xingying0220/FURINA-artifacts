#!/bin/bash
# 扩样重跑 v2：提高 KV cache 并发（gpu_mem 0.90→0.96），生成→守卫→双口径闸门
EXPLOG=/root/autodl-tmp/expand_run.log
PY=/root/autodl-tmp/envs/soup/bin/python
REC=/root/autodl-tmp/a4gen/records_expand300.jsonl
cd /root/autodl-tmp || exit 1

echo "[expand2] rerun start (gpu_mem=0.96) at $(date)" >> "$EXPLOG"
$PY scripts/eval_a4_generation.py \
    --a5_val /root/autodl-tmp/a4gen/expand300_input.jsonl \
    --gpu_mem 0.96 \
    --out "$REC" >> "$EXPLOG" 2>&1
rc=$?
if [ $rc -ne 0 ]; then
  echo "[expand2] FATAL: rerun generation rc=$rc at $(date)" >> "$EXPLOG"; exit 1
fi
N=$(wc -l < "$REC" 2>/dev/null || echo 0)
if [ "$N" -ne 300 ]; then
  echo "[expand2] FATAL: records_expand300 lines=$N expect 300 at $(date)" >> "$EXPLOG"; exit 1
fi
echo "[expand2] generation done (n=$N) at $(date)" >> "$EXPLOG"

echo "[expand2] gates dual-protocol start at $(date)" >> "$EXPLOG"
$PY scripts/eval_a4_gate.py \
    --records "$REC" \
    --out /root/autodl-tmp/a4gen/gates_expand300.jsonl \
    --dims3_out /root/autodl-tmp/a4gen/gates_expand300_d3.jsonl \
    >> "$EXPLOG" 2>&1
rc=$?
if [ $rc -ne 0 ]; then
  echo "[expand2] FATAL: gates rc=$rc at $(date)" >> "$EXPLOG"; exit 1
fi

echo "[expand2] EXPAND_DONE at $(date)" >> "$EXPLOG"
