#!/bin/bash
# challenge450 接力链：等 TEST_DONE 后跑 generate 线 + MATCH/GATE 判官
# select 侧不跑（join student_cv_full 既有结果）
BASE=/root/autodl-tmp
PY=$BASE/envs/soup/bin/python
LOG=$BASE/challenge450.log

echo "[c450] watcher start $(date)" >> "$LOG"
while ! grep -q TEST_DONE "$BASE/eval_combo_test_rerun.log" 2>/dev/null; do
  if grep -q FATAL "$BASE/eval_combo_test_rerun.log" 2>/dev/null; then
    echo "[c450] FATAL: test eval failed, abort $(date)" >> "$LOG"; exit 1
  fi
  sleep 300
done
echo "[c450] test done, build input $(date)" >> "$LOG"

$PY scripts/_build_challenge450.py >> "$LOG" 2>&1 || { echo "[c450] FATAL build $(date)" >> "$LOG"; exit 1; }

$PY scripts/unified_router.py \
    --payloads $BASE/gen_challenge450_input.jsonl \
    --out $BASE/gen_challenge450_output.jsonl \
    --gpu_mem 0.96 --use_retrieval >> "$LOG" 2>&1 \
  || { echo "[c450] FATAL router $(date)" >> "$LOG"; exit 1; }

$PY scripts/eval_router_judges.py --mode challenge \
    --input $BASE/gen_challenge450_output.jsonl \
    --payloads $BASE/gen_challenge450_input.jsonl \
    --select_results $BASE/ablation/student_cv_full.jsonl \
    --out $BASE/gates_challenge450.jsonl >> "$LOG" 2>&1 \
  || { echo "[c450] FATAL judges $(date)" >> "$LOG"; exit 1; }

echo "[c450] CHALLENGE450_DONE $(date)" >> "$LOG"
