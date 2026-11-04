#!/bin/bash
# A4-only 消融: 去掉全部上游报告(A1/A2/A3), A4 只看 candidates+检索+票数
# 目的: 回答"流水线 vs 直接用 A4+票数"——审稿人必问
# 触发: 主链 chain_test_a5 完成(^DONE$, GPU 空闲); 完成后写 DONE_A4ONLY
#       a2probe_v2 等此标记再启动, 形成 chain4 -> a4only -> a2probe -> A5 串行
BASE=/root/autodl-tmp
PY=$BASE/envs/soup/bin/python
ABL=$BASE/ablation
LOG=$BASE/chain_a4only.log
echo "[a4only] started at $(date)" > $LOG

while ! grep -q "^DONE$" $BASE/chain_test_a5.log 2>/dev/null; do sleep 300; done
echo "[a4only] main chain done at $(date)" >> $LOG

cd $BASE
$PY scripts/eval_student_pipeline.py --tag combo --use_retrieval --route_t 0.3 \
  --drop A1,A2,A3 --start_stage A4 --cache_dir $BASE/stage_cache_full \
  --out $ABL/student_a4only.jsonl > $ABL/eval_a4only.log 2>&1
grep -iE 'top1_acc' $ABL/eval_a4only.log | tail -1 >> $LOG
echo "[a4only] DONE at $(date)" >> $LOG
echo "DONE_A4ONLY" >> $LOG
