#!/bin/bash
# 守候：学生 1858 评测结束后
#   重生成 A5 数据（含 A1 完整画像 + BGE-M3 检索案例）-> 复用旧 flash 目标
#   -> 合并到 sft_data_t3ret -> 自检 -> 显存实测 -> 正式训练 A5
# 评测结束前本脚本只 sleep，零 CPU/GPU 开销。
PYTHON=/root/autodl-tmp/envs/soup/bin/python
SCRIPTS=/root/autodl-tmp/scripts
LOG=/root/autodl-tmp/logs/eval_then_a5_waiter.log
GENLOG=/root/autodl-tmp/logs/a5_regen_t3ret.log
MERGELOG=/root/autodl-tmp/logs/a5_merge_t3ret.log
PROBELOG=/root/autodl-tmp/logs/probe_A5_t3ret.log
TRAINLOG=/root/autodl-tmp/logs/train_A5_t3ret.log
WORK=/root/autodl-tmp/a5_work_t3ret
SFT=/root/autodl-tmp/sft_data_t3ret

echo "$(date): waiter v2 started" >> $LOG

# 1. 等评测进程结束
while pgrep -f "eval_student_pipeline.py" > /dev/null; do
    sleep 300
done
echo "$(date): eval ended" >> $LOG

# 2. 等 GPU 释放
while true; do
    USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    if [ "$USED" -lt 2000 ]; then break; fi
    sleep 30
done
echo "$(date): GPU free" >> $LOG

# 3. 重生成 payload（A1 画像 + 检索案例）
mkdir -p $WORK
cd $SCRIPTS
$PYTHON gen_a5_payloads.py --add_profile --add_retrieval --work_dir $WORK \
    > $GENLOG 2>&1
if [ $? -ne 0 ]; then
    echo "$(date): payload generation FAILED, STOP" >> $LOG
    exit 1
fi

# 4. 复用旧 flash 争议目标（channel_b.jsonl），零 API 成本
cp /root/autodl-tmp/a5_work/channel_b.jsonl $WORK/channel_b.jsonl

# 5. 合并
$PYTHON merge_a5.py --work_dir $WORK --out_dir $SFT > $MERGELOG 2>&1
if [ $? -ne 0 ]; then
    echo "$(date): merge FAILED, STOP" >> $LOG
    exit 1
fi
cat $MERGELOG >> $LOG

# 6. 自检
$PYTHON check_a4_blocks.py $SFT >> $LOG 2>&1
if [ $? -ne 0 ]; then
    echo "$(date): block check FAILED, STOP" >> $LOG
    exit 1
fi

# 7. 显存实测：50 样本 @2048
$PYTHON train_qlora.py --agent A5 --tag a5probe --data_dir $SFT \
    --max_samples 50 --epochs 1 --max_length 2048 > $PROBELOG 2>&1
RC=$?
MAXLEN=2048
if [ $RC -ne 0 ]; then
    echo "$(date): probe @2048 failed, trying 1536" >> $LOG
    $PYTHON train_qlora.py --agent A5 --tag a5probe --data_dir $SFT \
        --max_samples 50 --epochs 1 --max_length 1536 > $PROBELOG 2>&1
    if [ $? -ne 0 ]; then
        echo "$(date): probe @1536 also failed, STOP" >> $LOG
        exit 1
    fi
    MAXLEN=1536
fi
echo "$(date): probe passed max_length=$MAXLEN" >> $LOG

# 8. 等显存释放
while true; do
    USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    if [ "$USED" -lt 2000 ]; then break; fi
    sleep 30
done

# 9. 正式训练 A5（3 epochs）
echo "$(date): A5 full training start (max_length=$MAXLEN)" >> $LOG
$PYTHON train_qlora.py --agent A5 --tag t3ret --data_dir $SFT \
    --epochs 3 --max_length $MAXLEN > $TRAINLOG 2>&1
echo "$(date): A5 training done rc=$?" >> $LOG
