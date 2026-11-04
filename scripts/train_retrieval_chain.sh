#!/bin/bash
# 检索版训练链：等 SFT 生成 → A2 → A3 → A4
# A1 不需要检索，复用现有 A1

PYTHON=/root/autodl-tmp/envs/soup/bin/python
SCRIPTS=/root/autodl-tmp/scripts
ADAPTER_BASE=/root/autodl-tmp/adapters
SFT_DIR=/root/autodl-tmp/sft_data_t3_retrieval
TAG=t3ret
SEED=42
LOG_DIR=/root/autodl-tmp/logs

cd $SCRIPTS

# 等 SFT 数据生成完成
echo "$(date): waiting for SFT generation to complete..." | tee -a $LOG_DIR/train_retrieval_chain.log
while true; do
    if [ -f "$SFT_DIR/A2_train.jsonl" ] && [ -f "$SFT_DIR/A3_train.jsonl" ] && [ -f "$SFT_DIR/A4_train.jsonl" ]; then
        # 检查文件非空
        a2_lines=$(wc -l < "$SFT_DIR/A2_train.jsonl")
        a3_lines=$(wc -l < "$SFT_DIR/A3_train.jsonl")
        a4_lines=$(wc -l < "$SFT_DIR/A4_train.jsonl")
        if [ "$a2_lines" -gt 100 ] && [ "$a3_lines" -gt 100 ] && [ "$a4_lines" -gt 100 ]; then
            echo "$(date): SFT data ready: A2=$a2_lines A3=$a3_lines A4=$a4_lines" | tee -a $LOG_DIR/train_retrieval_chain.log
            break
        fi
    fi
    sleep 30
done

# 复制 A1（不需要检索，复用 T1 版本）
echo "$(date): copying A1 adapter (no retrieval needed)" | tee -a $LOG_DIR/train_retrieval_chain.log
if [ ! -d "$ADAPTER_BASE/A1_${TAG}_seed${SEED}" ]; then
    cp -r "$ADAPTER_BASE/A1_t1a3fix_seed42" "$ADAPTER_BASE/A1_${TAG}_seed${SEED}"
    echo "  copied A1_t1a3fix -> A1_${TAG}" | tee -a $LOG_DIR/train_retrieval_chain.log
fi

# 训练 A2
echo "$(date): training A2..." | tee -a $LOG_DIR/train_retrieval_chain.log
$PYTHON train_qlora.py --agent A2 --data_dir $SFT_DIR --tag $TAG --seed $SEED > $LOG_DIR/train_A2_${TAG}.log 2>&1
echo "$(date): A2 done" | tee -a $LOG_DIR/train_retrieval_chain.log

# 训练 A3
echo "$(date): training A3..." | tee -a $LOG_DIR/train_retrieval_chain.log
$PYTHON train_qlora.py --agent A3 --data_dir $SFT_DIR --tag $TAG --seed $SEED > $LOG_DIR/train_A3_${TAG}.log 2>&1
echo "$(date): A3 done" | tee -a $LOG_DIR/train_retrieval_chain.log

# 训练 A4
echo "$(date): training A4..." | tee -a $LOG_DIR/train_retrieval_chain.log
$PYTHON train_qlora.py --agent A4 --data_dir $SFT_DIR --tag $TAG --seed $SEED > $LOG_DIR/train_A4_${TAG}.log 2>&1
echo "$(date): A4 done" | tee -a $LOG_DIR/train_retrieval_chain.log

echo "$(date): all retrieval training complete!" | tee -a $LOG_DIR/train_retrieval_chain.log
