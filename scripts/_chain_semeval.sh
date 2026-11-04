#!/bin/bash
# SOTA 对比链：等 xenc 基线 DONE 后，在 SemEval-2017 Task 3 Subtask A 上零样本评测
# 配置：完整四阶段链（tag=t3，未过滤适配器），payload 内票数全 0（Qatar Living 无投票信号）
BASE=/root/autodl-tmp
PY=$BASE/envs/soup/bin/python
LOG=$BASE/semeval_zeroshot.log
XLOG=$BASE/xenc_baseline.log
OUT=$BASE/student_semeval_A_results.jsonl
cd $BASE || exit 1

echo "[semeval-chain] watcher start $(date)" >> $LOG
# 2880*300s = 240h
for i in $(seq 1 2880); do
  if grep -q XENC_DONE $XLOG 2>/dev/null; then break; fi
  sleep 300
done
if ! grep -q XENC_DONE $XLOG 2>/dev/null; then
  echo "[semeval-chain] FATAL: timeout waiting XENC_DONE $(date)" >> $LOG; exit 1
fi

echo "[semeval-chain] eval start $(date)" >> $LOG
$PY scripts/eval_student_pipeline.py \
  --payloads $BASE/semeval/payloads_semeval2017_A.jsonl \
  --n 293 --tag t3 --seed 42 \
  --cache_dir $BASE/stage_cache_semeval \
  --out $OUT >> $LOG 2>&1
rc=$?
if [ $rc -ne 0 ]; then
  echo "[semeval-chain] FATAL eval rc=$rc $(date)" >> $LOG; exit 1
fi
if [ ! -s $OUT ]; then
  echo "[semeval-chain] FATAL: no results $(date)" >> $LOG; exit 1
fi

echo "[semeval-chain] scoring $(date)" >> $LOG
$PY scripts/score_semeval.py \
  --results $OUT \
  --key $BASE/semeval/key_semeval2017_A.jsonl \
  --out $BASE/paper_data/semeval_zeroshot_report.json >> $LOG 2>&1

echo "[semeval-chain] SEMEVAL_DONE $(date)" >> $LOG
