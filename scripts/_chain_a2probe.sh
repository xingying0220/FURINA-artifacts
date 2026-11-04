#!/bin/bash
# A2 提示词探测: quote-first v2 提示词, 重跑 A2->A3->A4（独立缓存目录, 不污染主缓存）
# 触发条件: 主链 chain_test_a5 全部完成（grep 到 ^DONE$）
BASE=/root/autodl-tmp
PY=$BASE/envs/soup/bin/python
ABL=$BASE/ablation
CACHE=$BASE/stage_cache_a2probe
PROMPT=$BASE/prompts/a2_examiner_v2_quote_first.txt
LOG=$BASE/chain_a2probe.log
echo "[a2probe] started at $(date)" > $LOG

while ! grep -q "^DONE$" $BASE/chain_test_a5.log 2>/dev/null; do sleep 300; done
echo "[a2probe] main chain done at $(date)" >> $LOG

# 独立缓存: 拷贝 A1 与 RET（A2/A3/A4 用新提示词重跑）
mkdir -p $CACHE
cp $BASE/stage_cache/combo_A1.jsonl $CACHE/combo_A1.jsonl
cp $BASE/stage_cache/combo_RET.json $CACHE/combo_RET.json
echo "[a2probe] cache ready at $(date)" >> $LOG

cd $BASE
$PY scripts/eval_student_pipeline.py --tag combo --use_retrieval --route_t 0.3 \
  --start_stage A2 \
  --a2_sys_file $PROMPT \
  --cache_dir $CACHE \
  --out $ABL/student_a2probe.jsonl > $ABL/eval_a2probe.log 2>&1
grep -iE 'top1_acc' $ABL/eval_a2probe.log | tail -1 >> $LOG

# A2 级指标: 幻觉率 / 区分度 / 下游 acc（vs full_single 同题对照）
$PY scripts/_a2_probe_metrics.py $CACHE/combo_A2.jsonl $ABL/student_a2probe.jsonl --acc >> $LOG 2>&1
echo "[a2probe] DONE at $(date)" >> $LOG
echo "DONE" >> $LOG
