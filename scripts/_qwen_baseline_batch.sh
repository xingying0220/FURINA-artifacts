#!/bin/bash
# Qwen-Max 外部 judge 基线批次（批量模式，与主批次 DeepSeek 走同一 --outdir 路径）
# 修复：旧版逐题 while-read 循环因 python3 不在 PATH 导致 QID 全空，所有结果覆盖到 .json
LOG=/root/autodl-tmp/no_answer_qwen.log
INFILE=/root/autodl-tmp/no_accepted_eval_1000.jsonl
OUTDIR=/root/autodl-tmp/no_answer_results_qwen
mkdir -p $OUTDIR
echo "[qwen-batch] watcher start $(date)" >> $LOG

# 等 DASHSCOPE_API_KEY 配置好
while true; do
  if grep -q "^DASHSCOPE_API_KEY=sk" /root/autodl-tmp/.env 2>/dev/null; then
    echo "[qwen-batch] key found $(date)" >> $LOG
    break
  fi
  sleep 300
done

# 等主批次完成（按结果文件数判断，≥999 才启动）
while true; do
  N=$(ls /root/autodl-tmp/no_answer_results 2>/dev/null | wc -l)
  if [ "$N" -ge 999 ]; then
    echo "[qwen-batch] main batch finished ($N files), starting $(date)" >> $LOG
    break
  fi
  sleep 300
done

# 走批量模式（与 DeepSeek 主批次相同的 --outdir 路径，qid 提取已验证可用）
cd /root/autodl-tmp
nice -n 19 /root/autodl-tmp/envs/soup/bin/python scripts/run_zero_flow_v3.py \
  --in $INFILE \
  --outdir $OUTDIR \
  --judge_model qwen-max --peak_pause 0 >> $LOG 2>&1

echo "[qwen-batch] finished $(date)" >> $LOG
