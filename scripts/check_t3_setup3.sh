#!/bin/bash
echo '---all server scripts---'
ls /root/autodl-tmp/scripts/
echo '---eval scripts containing adapter/lora---'
grep -rl 'adapter\|lora\|peft\|LoRA' /root/autodl-tmp/scripts/*.py 2>/dev/null
echo '---eval_m1 content grep for adapter---'
grep -n 'adapter\|lora\|peft' /root/autodl-tmp/scripts/eval_m1_baseline.py 2>/dev/null | head
echo '---any run_t3 / t3 scripts?---'
ls /root/autodl-tmp/scripts/*t3* 2>/dev/null
ls /root/autodl-tmp/scripts/run_t3* 2>/dev/null
echo '---train script full args + output dir logic---'
sed -n '50,75p' /root/autodl-tmp/scripts/train_qlora.py
echo '---A5 data check---'
ls /root/autodl-tmp/sft_data/A5_*.jsonl 2>/dev/null && wc -l /root/autodl-tmp/sft_data/A5_*.jsonl
