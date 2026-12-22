#!/bin/bash
# chain4: test 集最终评测（单次，主结果；与消融表 full_single 同配置）-> A5_v1 训练
BASE=/root/autodl-tmp
PY=$BASE/envs/soup/bin/python
LOG=$BASE/chain_test_a5.log
echo "[chain4] started at $(date)" > $LOG

while ! grep -q "^DONE$" $BASE/chain_retrain_check.log 2>/dev/null; do sleep 120; done
echo "[chain4] retrain check done at $(date)" >> $LOG

cd $BASE

# ---- test 最终评测：全流水线（test 独立缓存目录，断点可续跑，不污染 val 缓存）----
echo "[chain4] starting TEST eval at $(date)" >> $LOG
$PY scripts/eval_student_pipeline.py \
  --tag combo --use_retrieval --route_t 0.3 \
  --payloads $BASE/test_payloads.jsonl --n 1860 \
  --cache_dir $BASE/stage_cache_test \
  --out $BASE/student_combo_test_results.jsonl > $BASE/eval_combo_test.log 2>&1
echo "[chain4] TEST eval done at $(date)" >> $LOG
grep -iE 'RESULT|top1_acc' $BASE/eval_combo_test.log | tail -3 >> $LOG

# A5 训练已挪至链尾（_chain_a4_last.sh，等 a2probe 完成后执行）
echo "DONE" >> $LOG
