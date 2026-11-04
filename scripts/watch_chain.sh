#!/bin/bash
# 等待整个 A2->A3->A4 训练链（run_seed1_from_a2.sh）结束，记录终态
LOG=/root/autodl-tmp/watch_chain.log
echo "[watch] start $(date)" > $LOG
while pgrep -f run_seed1_from_a2.sh >/dev/null 2>&1; do
  sleep 60
done
echo "[watch] training chain ended $(date)" >> $LOG
echo "[watch] chain log:" >> $LOG
cat /root/autodl-tmp/runs/seed1_a2_a4.log >> $LOG
for A in A3 A4; do
  D=/root/autodl-tmp/adapters/${A}_seed42/final
  echo "[watch] $A final:" >> $LOG
  ls -la $D >> $LOG 2>&1
  if [ -f $D/adapter_model.safetensors ]; then
    echo "[watch] $A adapter OK" >> $LOG
  else
    echo "[watch] WARNING: $A adapter missing" >> $LOG
  fi
done
echo "[watch] GPU state:" >> $LOG
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader >> $LOG
echo "[watch] done $(date)" >> $LOG
