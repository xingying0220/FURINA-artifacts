#!/bin/bash
# 等待 A4 训练完成 -> 创建 A1/A2/A3 软链接 -> 自动跑 dev 评测 -> 输出准确率
ADAPTER_BASE=/root/autodl-tmp/adapters
NEW_TAG=A4_v2
OLD_TAG=t3ret
SEED=42
EVAL_OUT=/root/autodl-tmp/student_A4v2_dev_results.jsonl
EVAL_LOG=/root/autodl-tmp/eval_A4v2_dev.log

while true; do
  if ! ps aux | grep train_qlora | grep -v grep | grep -q A4_v2; then
    echo "[watcher] training process gone at $(date)" > /root/autodl-tmp/watcher_eval.log
    ADAPTER=$ADAPTER_BASE/A4_${NEW_TAG}_seed${SEED}/final
    if [ -f "$ADAPTER/adapter_model.safetensors" ]; then
      echo "[watcher] A4 adapter found, setting up symlinks..." >> /root/autodl-tmp/watcher_eval.log
      break
    else
      echo "[watcher] no adapter model, waiting 30s..." >> /root/autodl-tmp/watcher_eval.log
      sleep 30
      if [ -f "$ADAPTER/adapter_model.safetensors" ]; then
        echo "[watcher] adapter appeared, setting up..." >> /root/autodl-tmp/watcher_eval.log
        break
      else
        echo "[watcher] training crashed, no adapter model" >> /root/autodl-tmp/watcher_eval.log
        exit 1
      fi
    fi
  fi
  sleep 60
done

# 创建 A1/A2/A3 软链接（用旧 t3ret adapter）
for A in A1 A2 A3; do
  NEW=$ADAPTER_BASE/${A}_${NEW_TAG}_seed${SEED}
  OLD=$ADAPTER_BASE/${A}_${OLD_TAG}_seed${SEED}
  if [ ! -e "$NEW" ]; then
    ln -s "$OLD" "$NEW"
    echo "[watcher] symlink $NEW -> $OLD" >> /root/autodl-tmp/watcher_eval.log
  fi
done

echo "[watcher] starting eval at $(date)" >> /root/autodl-tmp/watcher_eval.log
cd /root/autodl-tmp
/root/autodl-tmp/envs/soup/bin/python scripts/eval_student_pipeline.py \
  --tag $NEW_TAG \
  --use_retrieval \
  --out $EVAL_OUT > $EVAL_LOG 2>&1

echo "[watcher] eval done at $(date)" >> /root/autodl-tmp/watcher_eval.log

# 提取准确率
grep -i 'RESULT\|accuracy\|correct.*total\|eval.*acc' $EVAL_LOG | tail -5 >> /root/autodl-tmp/watcher_eval.log
echo "DONE" >> /root/autodl-tmp/watcher_eval.log
