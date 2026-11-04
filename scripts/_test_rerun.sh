#!/bin/bash
# SO test 终评重跑：与 chain4 同命令（combo 四适配器 + 检索 + route_t=0.3 单次贪心），附带内存看门狗
BASE=/root/autodl-tmp
PY=$BASE/envs/soup/bin/python
LOG=$BASE/eval_combo_test_rerun.log
cd $BASE || exit 1

# 内存看门狗：每 5 分钟记一次 free，若再次被 Killed 可回溯
( while true; do echo "$(date) $(free -g | awk 'NR==2{print "used="$3" avail="$7}')" >> $BASE/test_rerun_memwatch.log; sleep 300; done ) &
WPID=$!

echo "[test-rerun] start at $(date)" >> "$LOG"
$PY scripts/eval_student_pipeline.py \
    --tag combo --use_retrieval --route_t 0.3 \
    --payloads $BASE/test_payloads.jsonl --n 1860 \
    --cache_dir $BASE/stage_cache_test \
    --out $BASE/student_combo_test_results.jsonl >> "$LOG" 2>&1
rc=$?
kill $WPID 2>/dev/null
if [ $rc -ne 0 ]; then
  echo "[test-rerun] FATAL rc=$rc at $(date)" >> "$LOG"; exit 1
fi
N=$(wc -l < $BASE/student_combo_test_results.jsonl 2>/dev/null || echo 0)
if [ "$N" -lt 1850 ]; then
  echo "[test-rerun] FATAL: results lines=$N expect ~1860 at $(date)" >> "$LOG"; exit 1
fi
echo "[test-rerun] TEST_DONE n=$N at $(date)" >> "$LOG"
