#!/bin/bash
# 接续链：A3 QC → A4 train → A4 QC
# A3 训练已于 2026-10-03 15:45 完成；旧 orchestrator 在衔接处退出。
# 用 setsid nohup 启动，脱离 SSH 会话。
PYTHON=/root/autodl-tmp/envs/soup/bin/python
SCRIPTS=/root/autodl-tmp/scripts
SFT_DIR=/root/autodl-tmp/sft_data_t3_retrieval
TAG=t3ret
SEED=42
LOG_DIR=/root/autodl-tmp/logs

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
        echo "$(date): QC $agent FAIL (rc=$rc). Waiting for QC_GO ..." | tee -a $LOG_DIR/train_retrieval_chain_qc.log
        while [ ! -f /root/autodl-tmp/QC_GO ]; do
            sleep 60
        done
        rm -f /root/autodl-tmp/QC_GO
        echo "$(date): QC_GO received, continuing despite $agent FAIL" | tee -a $LOG_DIR/train_retrieval_chain_qc.log
        return 0
    fi
}

run_qc A3

echo "$(date): training A4..." | tee -a $LOG_DIR/train_retrieval_chain_qc.log
$PYTHON train_qlora.py --agent A4 --data_dir $SFT_DIR --tag $TAG --seed $SEED > $LOG_DIR/train_A4_${TAG}.log 2>&1
echo "$(date): A4 done" | tee -a $LOG_DIR/train_retrieval_chain_qc.log
sleep 60

run_qc A4

echo "$(date): all retrieval training + QC complete!" | tee -a $LOG_DIR/train_retrieval_chain_qc.log
