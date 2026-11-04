#!/bin/bash
# ============================================================
# 守候：A5 训练完成 + GPU 释放 -> 自动启动错题过滤重训链
#
# 零开销等待（sleep 60），不与 A5 训练抢任何资源。
# 完成判定（双标记，防止显存实测 probe 产生的早期 adapter 误触发）：
#   1. train_A5_t3ret.log 中出现 train_runtime（TRL 训练正常结束）
#   2. 无 --agent A5 的 train_qlora 进程残留
#   3. A5 final adapter safetensors 存在
# 随后等 GPU 显存 < 2000 MiB 再启动重训链。
#
# 手动取消：pkill -f wait_a5_then_retrain_correct.sh
# ============================================================
set -u

SCRIPTS=/root/autodl-tmp/scripts
LOG_DIR=/root/autodl-tmp/logs
LOG=$LOG_DIR/wait_a5_then_retrain_correct.log
TRAINLOG=$LOG_DIR/train_A5_t3ret.log
A5_FINAL=/root/autodl-tmp/adapters/A5_t3ret_seed42/final/adapter_model.safetensors

mkdir -p $LOG_DIR
echo "$(date): waiter started — waiting for A5 training to finish" >> $LOG

while true; do
    if grep -q "train_runtime" "$TRAINLOG" 2>/dev/null \
       && [ -f "$A5_FINAL" ] \
       && ! pgrep -f "train_qlora.py.*--agent A5" >/dev/null 2>&1; then
        echo "$(date): A5 training complete" >> $LOG
        break
    fi
    sleep 60
done

# 等 GPU 释放
while true; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' ')
    if [ "${used:-99999}" -lt 2000 ]; then
        echo "$(date): GPU free (${used} MiB)" >> $LOG
        break
    fi
    echo "$(date): GPU still busy (${used} MiB), waiting..." >> $LOG
    sleep 60
done

echo "$(date): launching retrain chain (correct-only)" >> $LOG
cd $SCRIPTS
nohup bash $SCRIPTS/retrain_chain_correct.sh >> $LOG_DIR/retrain_correct_nohup.log 2>&1 &
echo "$(date): chain launched pid=$!" >> $LOG
