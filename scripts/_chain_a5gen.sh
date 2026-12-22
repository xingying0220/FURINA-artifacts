#!/bin/bash
# A5 生成分支多模块实验（链尾）
# 触发: a2tool 两格完成(chain_a2tool.log ^DONE$), GPU 空闲, A5_v1 adapter 已训成
# 流程: GPU 三配置生成(eval_a5_generation.py) -> 教师 Flash 闸门 4 打分(eval_a5_gate.py)
# 设计: C1 单次 / C2 文本串联(不改稿,报告喂闸门) / C3 工具门控修订环;
#       盲评 S1/S3/S0 同构; 题集=A5_val 90 题(训练留出, 含 gold 锚点)
BASE=/root/autodl-tmp
PY=$BASE/envs/soup/bin/python
LOG=$BASE/chain_a4gen.log
echo "[a4gen] started at $(date)" > $LOG

while ! grep -q "^DONE$" $BASE/chain_a2tool.log 2>/dev/null; do sleep 300; done
echo "[a4gen] a2tool chain done at $(date)" >> $LOG

# FATAL 前置: A5_v1 adapter 必须存在（链序保证 A5 训练在 a2tool 之前完成）
if [ ! -f $BASE/adapters/A5_A5_v1_seed42/final/adapter_model.safetensors ]; then
  echo "FATAL: A5_A5_v1 adapter missing" >> $LOG
  exit 1
fi

cd $BASE
mkdir -p $BASE/a4gen

# ---- 阶段 1: GPU 三配置生成（约 30-60 min）----
echo "[a4gen] generation start at $(date)" >> $LOG
$PY scripts/eval_a5_generation.py --a5_tag A5_v1 --combo_tag combo \
  > $BASE/a4gen/generation.log 2>&1
if ! grep -q "^DONE$" $BASE/a4gen/generation.log; then
  echo "FATAL: generation failed, see a4gen/generation.log" >> $LOG
  exit 1
fi
NV=$(wc -l < $BASE/sft_data_a5/A5_val.jsonl)
NR=$(wc -l < $BASE/a4gen/records.jsonl)
echo "[a4gen] records $NR/$NV at $(date)" >> $LOG
if [ "$NR" -ne "$NV" ]; then echo "FATAL: records count mismatch" >> $LOG; exit 1; fi

# ---- 阶段 2: 教师 Flash 闸门打分（纯 API, 约 5-10 min）----
echo "[a4gen] teacher gate scoring start at $(date)" >> $LOG
$PY scripts/eval_a5_gate.py \
  > $BASE/a4gen/gate.log 2>&1
NG=$(wc -l < $BASE/a4gen/gates.jsonl 2>/dev/null || echo 0)
if [ "$NG" -ne "$NV" ]; then echo "FATAL: gates count $NG != $NV" >> $LOG; exit 1; fi
grep -aE "^(C[0-9]|student|revision|triggered|\[code|\[non)" $BASE/a4gen/gate.log >> $LOG
echo "[a4gen] ALL DONE at $(date)" >> $LOG
echo "DONE" >> $LOG
