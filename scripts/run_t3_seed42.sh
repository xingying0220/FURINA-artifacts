#!/bin/bash
# T3 金标修正版训练链：A1->A2->A3->A4 (sft_data_t3)，seed=42
# 训练完成后自动跑 val 全流水线评测
cd /root/autodl-tmp
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/root/autodl-tmp/envs/soup/bin/python
TAG=t3
SEED=42
DATA_DIR=/root/autodl-tmp/sft_data_t3
MAX_LEN=1536
EPOCHS=1

for AGENT in A1 A2 A3 A4; do
  echo "=== T3 Starting $AGENT at $(date) ==="
  $PY scripts/train_qlora.py \
    --agent $AGENT --seed $SEED --epochs $EPOCHS --max_length $MAX_LEN \
    --data_dir $DATA_DIR --tag $TAG \
    > runs/${AGENT}_${TAG}_seed${SEED}.log 2>&1
  RC=$?
  echo "=== T3 Finished $AGENT at $(date) exit=$RC ==="
  if [ $RC -ne 0 ]; then
    echo "ABORT: $AGENT failed with exit=$RC"
    exit $RC
  fi
  # 确认 final adapter 存在
  if [ ! -f /root/autodl-tmp/adapters/${AGENT}_${TAG}_seed${SEED}/final/adapter_model.safetensors ]; then
    echo "ABORT: ${AGENT}_${TAG}_seed${SEED}/final/adapter_model.safetensors missing"
    exit 1
  fi
done
echo "ALL_T3_A1_A4_DONE at $(date)"

# 自动评测 T3 学生流水线 vs 教师(0.6399)
echo "=== T3 Eval starting at $(date) ==="
$PY scripts/eval_student_pipeline.py \
  --tag $TAG --seed $SEED --n 1858 \
  --out /root/autodl-tmp/t3_student_val_results.jsonl \
  > runs/t3_eval_seed${SEED}.log 2>&1
RC=$?
echo "=== T3 Eval finished at $(date) exit=$RC ==="
