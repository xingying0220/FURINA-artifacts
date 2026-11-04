#!/bin/bash
# 等待 A2 训练进程结束，校验 adapter 落盘，确认 A3 自动启动
LOG=/root/autodl-tmp/watch_a2.log
echo "[watch] start $(date)" > $LOG
while pgrep -f 'train_qlora.py --agent A2' >/dev/null 2>&1; do
  sleep 30
done
echo "[watch] A2 process ended $(date)" >> $LOG
sleep 10
ls -la /root/autodl-tmp/adapters/A2_seed42/ >> $LOG 2>&1
if [ -f /root/autodl-tmp/adapters/A2_seed42/adapter_model.safetensors ]; then
  echo "[watch] A2 adapter OK" >> $LOG
else
  echo "[watch] WARNING: A2 adapter_model.safetensors missing" >> $LOG
fi
sleep 60
echo "[watch] chain log:" >> $LOG
cat /root/autodl-tmp/runs/seed1_a2_a4.log >> $LOG
echo "[watch] running training procs:" >> $LOG
ps -eo pid,etime,cmd | grep train_qlora | grep -v grep >> $LOG
echo "[watch] done $(date)" >> $LOG
