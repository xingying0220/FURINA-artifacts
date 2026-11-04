#!/bin/bash
# 链式 watcher：等待 dev 评测完成 -> 自动启动 A2_v2 训练
CHAIN_LOG=/root/autodl-tmp/chain_a2_train.log

while true; do
  # 评测 watcher 在评测结束后写入 DONE
  if grep -q "^DONE$" /root/autodl-tmp/watcher_eval.log 2>/dev/null; then
    echo "[chain] dev eval done, starting A2_v2 training at $(date)" > $CHAIN_LOG
    break
  fi
  sleep 120
done

cd /root/autodl-tmp
nohup /root/autodl-tmp/envs/soup/bin/python scripts/train_qlora.py \
  --agent A2 \
  --data_dir /root/autodl-tmp/sft_data_t3_retrieval_v2 \
  --tag A2_v2 \
  > /root/autodl-tmp/train_A2_v2.log 2>&1 &

echo "[chain] A2_v2 training started PID=$!" >> $CHAIN_LOG
