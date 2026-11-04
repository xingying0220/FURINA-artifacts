#!/bin/bash
# CV a4only 补跑（审稿补丁）：A4 只看 candidates+内嵌票数，无 A1/A2/A3 报告、无检索
# 口径与 _chain_cv.sh 网格一致（--tag cv --route_t 0.3，cv_payloads 1800 题）
# SO 对应格 student_a4only.jsonl=0.7260；本格回答"跨域下 A4 单独是否够"
# GPU 现空闲，直接跑；结束标记 DONE_CV_A4ONLY / FATAL_CV_A4ONLY
set -u
BASE=/root/autodl-tmp
PY=$BASE/envs/soup/bin/python
LOG=$BASE/chain_cv_a4only.log
cd $BASE

echo "[cv_a4only] start at $(date)" > $LOG
D=stage_cache_cv_a4only; mkdir -p $D

$PY scripts/eval_student_pipeline.py --tag cv --route_t 0.3 \
  --payloads $BASE/cv_payloads.jsonl --n 1800 --cache_dir $D \
  --drop A1,A2,A3 --start_stage A4 \
  --out ablation/student_cv_a4only.jsonl \
  > ablation/eval_cv_a4only.log 2>&1
rc=$?
echo "[cv_a4only] eval rc=$rc at $(date)" >> $LOG

cnt=$(wc -l < ablation/student_cv_a4only.jsonl 2>/dev/null || echo 0)
echo "[cv_a4only] n=$cnt" >> $LOG
grep -iE 'top1_acc' ablation/eval_cv_a4only.log | tail -1 >> $LOG

if [ $rc -eq 0 ] && [ "$cnt" = "1800" ]; then
  echo "[cv_a4only] DONE at $(date)" >> $LOG
  echo "DONE_CV_A4ONLY" >> $LOG
else
  echo "[cv_a4only] FATAL rc=$rc n=$cnt at $(date)" >> $LOG
  echo "FATAL_CV_A4ONLY" >> $LOG
fi
