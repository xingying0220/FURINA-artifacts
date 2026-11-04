#!/bin/bash
# 带质检门的训练链：A2(已完成) → QC → A3 → QC → A4 → QC
# QC 失败则暂停，等待 /root/autodl-tmp/QC_GO 文件出现后重试或继续
PYTHON=/root/autodl-tmp/envs/soup/bin/python
SCRIPTS=/root/autodl-tmp/scripts
ADAPTER_BASE=/root/autodl-tmp/adapters
SFT_DIR=/root/autodl-tmp/sft_data_t3_retrieval
TAG=t3ret
SEED=42
LOG_DIR=/root/autodl-tmp/logs
QC_DIR=/root/autodl-tmp/qc_reports

cd $SCRIPTS

run_qc() {
    local agent=$1
    echo "$(date): QC $agent ..." | tee -a $LOG_DIR/train_retrieval_chain_qc.log
    $PYTHON qc_agent.py --agent $agent --tag $TAG --seed $SEED --n 100 \
        > $LOG_DIR/qc_${agent}_${TAG}.log 2>&1
    local rc=$?
    if [ $rc -eq 0 ]; then
        echo "$(date): QC $agent PASS" | tee -a $LOG_DIR/train_retrieval_chain_qc.log
        return 0
    else
        echo "$(date): QC $agent FAIL (rc=$rc). Waiting for $QC_DIR/../QC_GO ..." | tee -a $LOG_DIR/train_retrieval_chain_qc.log
        # 等待人工确认：touch /root/autodl-tmp/QC_GO 后继续
        while [ ! -f /root/autodl-tmp/QC_GO ]; do
            sleep 60
        done
        rm -f /root/autodl-tmp/QC_GO
        echo "$(date): QC_GO received, continuing despite $agent FAIL" | tee -a $LOG_DIR/train_retrieval_chain_qc.log
        return 0
    fi
}

# 等 A2 训练完成（当前正在跑的进程）
echo "$(date): waiting for A2 train to finish..." | tee -a $LOG_DIR/train_retrieval_chain_qc.log
while pgrep -f "train_qlora.py --agent A2" > /dev/null; do
    sleep 120
done
echo "$(date): A2 train finished" | tee -a $LOG_DIR/train_retrieval_chain_qc.log
sleep 60  # 等显存释放

run_qc A2

# 训练 A3
echo "$(date): training A3..." | tee -a $LOG_DIR/train_retrieval_chain_qc.log
$PYTHON train_qlora.py --agent A3 --data_dir $SFT_DIR --tag $TAG --seed $SEED > $LOG_DIR/train_A3_${TAG}.log 2>&1
echo "$(date): A3 done" | tee -a $LOG_DIR/train_retrieval_chain_qc.log
sleep 60

run_qc A3

# 训练 A4
echo "$(date): training A4..." | tee -a $LOG_DIR/train_retrieval_chain_qc.log
$PYTHON train_qlora.py --agent A4 --data_dir $SFT_DIR --tag $TAG --seed $SEED > $LOG_DIR/train_A4_${TAG}.log 2>&1
echo "$(date): A4 done" | tee -a $LOG_DIR/train_retrieval_chain_qc.log
sleep 60

run_qc A4

echo "$(date): all retrieval training + QC complete!" | tee -a $LOG_DIR/train_retrieval_chain_qc.log
