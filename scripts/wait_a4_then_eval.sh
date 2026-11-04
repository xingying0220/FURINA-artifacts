#!/bin/bash
# 守候：A4 训练完成 → QC PASS → 自动学生全链评测
# A4 QC FAIL 时停止，等待人工确认（touch /root/autodl-tmp/EVAL_GO 后重跑本脚本手动评测）
PYTHON=/root/autodl-tmp/envs/soup/bin/python
SCRIPTS=/root/autodl-tmp/scripts
LOG=/root/autodl-tmp/logs/eval_waiter.log
QC_JSON=/root/autodl-tmp/qc_reports/qc_A4_t3ret.json

echo "$(date): waiter started" >> $LOG

# 1. 等 A4 训练进程结束
while pgrep -f "train_qlora.py --agent A4" > /dev/null; do
    sleep 300
done
echo "$(date): A4 train process ended" >> $LOG

# 2. 等 A4 QC 报告出现（链路脚本会自动跑 QC）
while [ ! -f $QC_JSON ]; do
    sleep 120
done
sleep 30
echo "$(date): QC report found" >> $LOG
cat $QC_JSON >> $LOG

# 3. PASS 判定
PASS=$($PYTHON -c "import json;print(json.load(open('$QC_JSON'))['PASS'])")
if [ "$PASS" != "True" ]; then
    echo "$(date): A4 QC FAIL, NOT running eval. Wait for human." >> $LOG
    exit 1
fi

# 4. 等 GPU 显存释放
while true; do
    USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    if [ "$USED" -lt 2000 ]; then break; fi
    sleep 30
done
echo "$(date): GPU free, starting student eval" >> $LOG

# 5. 学生全链评测（T3 检索版，val 1858 题）
cd $SCRIPTS
$PYTHON eval_student_pipeline.py --tag t3ret --seed 42 --use_retrieval \
    >> /root/autodl-tmp/logs/eval_student_t3ret.log 2>&1
echo "$(date): eval done rc=$?" >> $LOG
