#!/bin/bash
# 等 v2 评测释放 GPU 后自动开训 A4
LOG=/root/autodl-tmp/watcher_retrain.log
echo "[watcher] start $(date)" >> $LOG
# 数据校验
if [ ! -f /root/autodl-tmp/sft_data_t3_retrieval_v2/A4_train.jsonl ]; then
  echo "[watcher] ERROR: A4_train.jsonl missing, abort $(date)" >> $LOG; exit 1
fi
N=$(wc -l < /root/autodl-tmp/sft_data_t3_retrieval_v2/A4_train.jsonl)
if [ "$N" -lt 1000 ]; then
  echo "[watcher] ERROR: only $N rows, abort $(date)" >> $LOG; exit 1
fi
echo "[watcher] data ok: $N rows $(date)" >> $LOG
# 等 GPU 空闲（eval 进程退出）
while pgrep -f "eval_student_pipeline.py" > /dev/null; do sleep 120; done
echo "[watcher] eval done, GPU free $(date)" >> $LOG
sleep 30
cd /root/autodl-tmp
nohup /root/autodl-tmp/envs/soup/bin/python train_qlora.py --agent A4 --data_dir /root/autodl-tmp/sft_data_t3_retrieval_v2 --tag A4_v2 > /root/autodl-tmp/train_A4_v2.log 2>&1 &
echo "[watcher] train started pid=$! $(date)" >> $LOG
