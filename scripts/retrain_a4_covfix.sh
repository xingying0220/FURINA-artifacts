#!/bin/bash
# A4 覆盖修复一键管线（人工确认后再执行；当前 t3ret 评测不受影响）
# 步骤：重生成 SFT（仅 A4 有变化）-> 训练 A4(t3covfix) -> QC -> 建 A1-A3 复用符号链接
# 用法：nohup bash retrain_a4_covfix.sh > /root/autodl-tmp/logs/retrain_a4_covfix.log 2>&1 &
set -e

PY=/root/autodl-tmp/envs/soup/bin/python
cd /root/autodl-tmp/scripts

DATA=/root/autodl-tmp/sft_data_t3ret_covfix
TAG=t3covfix
CAND=600    # 每个候选正文截断字符数
RTOPK=2     # 检索案例保留条数
RCHARS=400  # 检索 excerpt 截断字符数

echo "$(date): regenerate SFT -> $DATA"
$PY prepare_sft_data_t3.py \
    --use_retrieval --a4_votes \
    --a4_cand_chars $CAND --a4_ret_topk $RTOPK --a4_ret_chars $RCHARS \
    --out_dir $DATA

echo "$(date): train A4 tag=$TAG"
$PY train_qlora.py --agent A4 --data_dir $DATA --tag $TAG --seed 42

echo "$(date): QC A4 tag=$TAG"
$PY qc_agent.py --agent A4 --tag $TAG --seed 42 --n 100 --cand_chars $CAND

# A1-A3 复用现有 t3ret adapter：同名符号链接，使 --tag $TAG 可跑完整链路
for a in A1 A2 A3; do
    ln -sfn /root/autodl-tmp/adapters/${a}_t3ret_seed42 \
            /root/autodl-tmp/adapters/${a}_${TAG}_seed42
done

echo "$(date): ALL DONE. QC PASS 后评测命令："
echo "$PY eval_student_pipeline.py --tag $TAG --seed 42 --use_retrieval \\"
echo "    --a4_cand_chars $CAND --a4_ret_topk $RTOPK --a4_ret_chars $RCHARS \\"
echo "    --out /root/autodl-tmp/student_${TAG}_retrieval_val_results.jsonl"
