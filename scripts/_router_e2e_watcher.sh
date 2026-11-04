#!/bin/bash
# router 端到端评测自动接力：等 router_smoke SMOKE_OK -> E2E(150 sel+60 gen)
# -> challenge(90 always-generate) -> judges(API) -> E2E_OK
# 由 _rsmoke_watcher 先行（smoke 通过才放行）；SMOKE_FAIL 则中止等人工。
LOG=/root/autodl-tmp/router_e2e.log
SMOKE=/root/autodl-tmp/router_smoke.log
PY=/root/autodl-tmp/envs/soup/bin/python
cd /root/autodl-tmp || exit 1
echo "[e2ew] watcher started at $(date)" >> $LOG

# ---- 1. 等冒烟结论（超时 48h）----
deadline=$(( $(date +%s) + 172800 ))
while [ $(date +%s) -lt $deadline ]; do
  if grep -q SMOKE_OK $SMOKE 2>/dev/null; then break; fi
  if grep -q SMOKE_FAIL $SMOKE 2>/dev/null; then
    echo "[e2ew] FATAL: smoke failed, abort" >> $LOG; exit 1; fi
  sleep 300
done
if ! grep -q SMOKE_OK $SMOKE 2>/dev/null; then
  echo "[e2ew] FATAL: smoke timeout" >> $LOG; exit 1; fi
echo "[e2ew] smoke OK detected at $(date)" >> $LOG

# ---- 2. E2E 混合跑（150 select + 60 generate，vLLM + 5 LoRA）----
$PY scripts/unified_router.py --payloads router_e2e_input.jsonl \
   --out router_e2e_output.jsonl >> $LOG 2>&1 \
  || { echo "[e2ew] FATAL: e2e router run" >> $LOG; exit 1; }
echo "[e2ew] e2e router done at $(date)" >> $LOG

# ---- 3. challenge 生成（90 带候选题走 generate 线）----
$PY scripts/unified_router.py --payloads gen_challenge_input.jsonl \
   --out gen_challenge_output.jsonl >> $LOG 2>&1 \
  || { echo "[e2ew] FATAL: challenge gen run" >> $LOG; exit 1; }
echo "[e2ew] challenge gen done at $(date)" >> $LOG

# ---- 4. judges：e2e 闸门（student vs gold 配对）----
$PY scripts/eval_router_judges.py --mode e2e --input router_e2e_output.jsonl \
   --out gate_e2e.jsonl >> $LOG 2>&1 \
  || { echo "[e2ew] FATAL: e2e judges" >> $LOG; exit 1; }

# ---- 5. judges：challenge 对照（implicit acc vs select acc）----
$PY scripts/eval_router_judges.py --mode challenge --input gen_challenge_output.jsonl \
   --payloads gen_challenge_input.jsonl \
   --select_results ablation/student_cv_full.jsonl \
   --out gate_challenge.jsonl >> $LOG 2>&1 \
  || { echo "[e2ew] FATAL: challenge judges" >> $LOG; exit 1; }

echo "[e2ew] E2E_OK at $(date)" >> $LOG
