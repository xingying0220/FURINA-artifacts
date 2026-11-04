#!/bin/bash
# 查 A2/A4 各 adapter 版本的训练数据血缘
cd /root/autodl-tmp
for f in logs/train_A2_A2_v2_3ep.log logs/train_A4_A4_v2.log \
         logs/train_A2_t3retc.log logs/train_A4_t3retc.log \
         logs/train_A2_t3ret.log logs/train_A4_t3ret.log \
         logs/train_A3_t3ret.log logs/train_A1_t3ret.log; do
  echo "== $f"
  if [ -f "$f" ]; then
    grep -iE 'data_dir|num_train|epoch|samples|dataset|loading' "$f" | head -5
  else
    echo "(missing)"
  fi
done
echo '=== sft dirs ==='
for d in sft_data_t3ret sft_data_t3_retrieval_v2 sft_data_t3ret_correct sft_data_t3_retrieval sft_data_t3; do
  echo "-- $d"
  wc -l $d/A1_train.jsonl $d/A2_train.jsonl $d/A3_train.jsonl $d/A4_train.jsonl 2>/dev/null
done
echo '=== adapter mtimes ==='
ls -ld adapters/A2_A2_v2_3ep_seed42 adapters/A4_A4_v2_seed42 adapters/A2_t3ret_seed42 adapters/A3_t3ret_seed42 adapters/A4_t3ret_seed42 2>/dev/null
echo '=== t3ret SFT 是否含 votes 块（A4 样本抽查）==='
head -1 sft_data_t3ret/A4_train.jsonl 2>/dev/null | grep -o 'Vote Counts' | head -1
head -1 sft_data_t3ret/A4_train.jsonl 2>/dev/null | grep -o 'Retrieved case' | head -1
echo '=== t3ret_correct / v2 A4 抽查 ==='
head -1 sft_data_t3ret_correct/A4_train.jsonl 2>/dev/null | grep -o 'Vote Counts' | head -1
head -1 sft_data_t3_retrieval_v2/A2_train.jsonl 2>/dev/null | grep -o 'Retrieved case' | head -1
