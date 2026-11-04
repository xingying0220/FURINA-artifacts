#!/bin/bash
# R3: cross-encoder 基线链 —— 等 canonical test DONE 后训练+评测 BERT 排序基线
BASE=/root/autodl-tmp
PY=$BASE/envs/soup/bin/python
LOG=$BASE/xenc_baseline.log
CLOG=$BASE/eval_canonical_test.log
cd $BASE || exit 1

export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}
export TOKENIZERS_PARALLELISM=false

echo "[xenc-chain] watcher start $(date)" >> $LOG
# 2880*300s = 240h：canonical test 排在 filtered A3/A4 之后（~11-03 08:30），48h 不够
for i in $(seq 1 2880); do
  if grep -q CANONICAL_TEST_DONE $CLOG 2>/dev/null; then break; fi
  sleep 300
done
if ! grep -q CANONICAL_TEST_DONE $CLOG 2>/dev/null; then
  echo "[xenc-chain] FATAL: timeout waiting CANONICAL_TEST_DONE $(date)" >> $LOG; exit 1
fi

echo "[xenc-chain] train start $(date)" >> $LOG
$PY scripts/train_xenc_baseline.py >> $LOG 2>&1
rc=$?
if [ $rc -ne 0 ]; then
  echo "[xenc-chain] FATAL rc=$rc $(date)" >> $LOG; exit 1
fi
if [ ! -f $BASE/paper_data/xenc_baseline_report.json ]; then
  echo "[xenc-chain] FATAL: report missing $(date)" >> $LOG; exit 1
fi
echo "[xenc-chain] XENC_DONE $(date)" >> $LOG

# 顺手把 tab:xenc 生成好；val 行需要与 full chain 的逐题预测配对，
# 所以只有在显式给了 FULL_VAL 时才做配对，否则 val 只报 CE 自己的 acc。
TBL_ARGS=""
if [ -n "$FULL_VAL" ] && [ -f "$FULL_VAL" ]; then TBL_ARGS="--full-val $FULL_VAL"; fi
if [ -f $BASE/scripts/make_pending_tables.py ]; then
  $PY $BASE/scripts/make_pending_tables.py --base $BASE $TBL_ARGS >> $LOG 2>&1 \
    && echo "[xenc-chain] TABLES_DONE $(date)" >> $LOG
else
  echo "[xenc-chain] WARN: make_pending_tables.py not uploaded $(date)" >> $LOG
fi
