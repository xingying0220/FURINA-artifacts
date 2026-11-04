#!/bin/bash
# canonical(woA2+a3route) SO test 补跑：等 filtered 链 DONE 后 A4-only 重跑
# 独立缓存目录，避免污染 stage_cache_test（教训：消融禁止共用主缓存）
BASE=/root/autodl-tmp
PY=$BASE/envs/soup/bin/python
LOG=$BASE/eval_canonical_test.log
FLOG=$BASE/logs/chain_filtered.log
cd $BASE || exit 1

echo "[canonical-test] watcher start $(date)" >> $LOG
# 2880*300s = 240h：filtered A3/A4 训练 + val 评测使 DONE_FILTERED_ALL 推到 ~11-03，72h 余量不足
for i in $(seq 1 2880); do
  if grep -q DONE_FILTERED_ALL $FLOG 2>/dev/null; then break; fi
  sleep 300
done
if ! grep -q DONE_FILTERED_ALL $FLOG 2>/dev/null; then
  echo "[canonical-test] FATAL: timeout waiting DONE_FILTERED_ALL $(date)" >> $LOG; exit 1
fi

D=$BASE/stage_cache_test_canonical
mkdir -p $D
cp $BASE/stage_cache_test/combo_A1.jsonl $BASE/stage_cache_test/combo_A3.jsonl \
   $BASE/stage_cache_test/combo_RET.json $D/ || {
  echo "[canonical-test] FATAL: cache cp failed $(date)" >> $LOG; exit 1; }

( while true; do echo "$(date) $(free -g | awk 'NR==2{print "used="$3" avail="$7}')" >> $BASE/canonical_test_memwatch.log; sleep 300; done ) &
WPID=$!

echo "[canonical-test] eval start $(date)" >> $LOG
$PY scripts/eval_student_pipeline.py \
    --tag combo --use_retrieval --route_t 0.3 \
    --payloads $BASE/test_payloads.jsonl --n 1860 \
    --cache_dir $D --drop A2 --a3_route votes --start_stage A4 \
    --out $BASE/student_canonical_test_results.jsonl >> $LOG 2>&1
rc=$?
kill $WPID 2>/dev/null
if [ $rc -ne 0 ]; then
  echo "[canonical-test] FATAL rc=$rc $(date)" >> $LOG; exit 1
fi
N=$(wc -l < $BASE/student_canonical_test_results.jsonl 2>/dev/null || echo 0)
if [ "$N" -lt 1850 ]; then
  echo "[canonical-test] FATAL: results lines=$N expect ~1860 $(date)" >> $LOG; exit 1
fi
echo "[canonical-test] CANONICAL_TEST_DONE n=$N $(date)" >> $LOG
