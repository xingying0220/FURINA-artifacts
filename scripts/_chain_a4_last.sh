#!/bin/bash
# A5 训练挪至链尾: 等 a2probe 完成 -> A5_v1 训练（2 epochs）
BASE=/root/autodl-tmp
PY=$BASE/envs/soup/bin/python
LOG=$BASE/chain_a5_last.log
echo "[a5last] started at $(date)" > $LOG

while ! grep -q "^DONE$" $BASE/chain_a2probe.log 2>/dev/null; do sleep 300; done
echo "[a5last] a2probe done at $(date)" >> $LOG

cd $BASE
echo "[a5last] starting A5_v1 training at $(date)" >> $LOG
$PY scripts/train_qlora.py --agent A5 --data_dir $BASE/sft_data_a5 \
  --tag A5_v1 --epochs 2 > $BASE/train_A5_v1.log 2>&1
echo "[a5last] A5 training done at $(date)" >> $LOG
grep -aiE 'DONE' $BASE/train_A5_v1.log | tail -1 >> $LOG
echo "DONE" >> $LOG
