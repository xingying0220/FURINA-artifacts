#!/bin/bash
echo '---T3 dirs---'
ls /root/autodl-tmp/sft_data_t3/
echo '---counts per agent---'
for a in A1 A2 A3 A4 A5; do
  echo "== $a =="
  wc -l /root/autodl-tmp/sft_data_t3/$a/*.jsonl 2>/dev/null
done
echo '---train script head---'
head -120 /root/autodl-tmp/scripts/train_qlora.py
echo '---existing adapters---'
ls -la /root/autodl-tmp/adapters/ 2>/dev/null
