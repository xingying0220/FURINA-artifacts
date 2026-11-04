#!/bin/bash
# a2_tool 实验链: 等链尾 A5 训练完成 -> a2tool(纯注入) -> a2tool_gate(注入+门控)
# 与 full_single 的唯一变量 = --a2_tool；两格缓存各自独立（教训：禁止共用主缓存）
BASE=/root/autodl-tmp
PY=$BASE/envs/soup/bin/python
LOG=$BASE/chain_a2tool.log
echo "[a2tool] started at $(date)" > $LOG

while ! grep -q "^DONE$" $BASE/chain_a5_last.log 2>/dev/null; do sleep 300; done
echo "[a2tool] a5_last done at $(date)" >> $LOG

cd $BASE

# ---- Config 1: a2tool（纯注入）。A1/RET 复用 stage_cache_full 干净缓存，A2 起全重跑 ----
C1=$BASE/stage_cache_a2tool
mkdir -p $C1
cp $BASE/stage_cache_full/combo_A1.jsonl $BASE/stage_cache_full/combo_RET.json $C1/
echo "[a2tool] config1 a2tool (inject-only) start at $(date)" >> $LOG
$PY scripts/eval_student_pipeline.py --tag combo --use_retrieval --route_t 0.3 \
  --a2_tool $BASE/tool_cache_val.jsonl \
  --start_stage A2 --cache_dir $C1 \
  --out $BASE/ablation/student_a2tool.jsonl > $BASE/ablation/eval_a2tool.log 2>&1
N1=$(wc -l < $BASE/ablation/student_a2tool.jsonl 2>/dev/null || echo 0)
if [ "$N1" -ne 1858 ]; then echo "FATAL: a2tool n=$N1" >> $LOG; exit 1; fi
echo "[a2tool] config1 done at $(date), n=$N1" >> $LOG

# ---- Config 2: a2tool_gate（注入+门控）。门控是 A2 后处理不改生成，A2 缓存复用 config1 ----
C2=$BASE/stage_cache_a2tool_gate
mkdir -p $C2
cp $C1/combo_A1.jsonl $C1/combo_RET.json $C1/combo_A2.jsonl $C2/
echo "[a2tool] config2 a2tool_gate (inject+gate) start at $(date)" >> $LOG
$PY scripts/eval_student_pipeline.py --tag combo --use_retrieval --route_t 0.3 \
  --a2_tool $BASE/tool_cache_val.jsonl --a2_tool_gate \
  --start_stage A3 --cache_dir $C2 \
  --out $BASE/ablation/student_a2tool_gate.jsonl > $BASE/ablation/eval_a2tool_gate.log 2>&1
N2=$(wc -l < $BASE/ablation/student_a2tool_gate.jsonl 2>/dev/null || echo 0)
if [ "$N2" -ne 1858 ]; then echo "FATAL: a2tool_gate n=$N2" >> $LOG; exit 1; fi
echo "[a2tool] config2 done at $(date), n=$N2" >> $LOG

$PY scripts/_acc_a2tool.py >> $LOG 2>&1
echo "DONE" >> $LOG
