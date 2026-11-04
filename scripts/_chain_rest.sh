#!/bin/bash
# 重排队列（A5 优先）：等 a2tool config1 跑完 -> A5 训练 -> a5gen 生成+闸门 -> a2tool config2
# 前置：旧 a2tool/a5gen watcher 已被 kill；config1 python 继续跑到自然结束
BASE=/root/autodl-tmp
PY=$BASE/envs/soup/bin/python
LOG=$BASE/chain_rest.log
echo "[rest] started at $(date)" > $LOG

# ---- 0. 等 config1 (a2tool inject-only) 自然完成：jsonl 满 1858 且 eval 进程退出 ----
while true; do
  N=$(wc -l < $BASE/ablation/student_a2tool.jsonl 2>/dev/null || echo 0)
  P=$(pgrep -fc "eval_student_pipeline.py" || true)
  if [ "$N" -eq 1858 ] && [ "$P" -eq 0 ]; then break; fi
  sleep 300
done
echo "[rest] a2tool config1 done at $(date), n=$N" >> $LOG
sleep 60  # 等显存释放

# ---- 1. A5_v1 训练（schema 已修复）----
cd $BASE
echo "[rest] A5_v1 training start at $(date)" >> $LOG
$PY scripts/train_qlora.py --agent A5 --data_dir $BASE/sft_data_a5 \
  --tag A5_v1 --epochs 2 > $BASE/train_A5_v1.log 2>&1
if [ ! -f $BASE/adapters/A5_A5_v1_seed42/final/adapter_model.safetensors ]; then
  echo "FATAL: A5 training failed, see train_A5_v1.log" >> $LOG
  exit 1
fi
echo "[rest] A5 training done at $(date)" >> $LOG

# ---- 2. a5gen 四配置生成 + 教师闸门 ----
mkdir -p $BASE/a5gen
echo "[rest] a5gen generation start at $(date)" >> $LOG
$PY scripts/eval_a5_generation.py --a5_tag A5_v1 --combo_tag combo \
  > $BASE/a5gen/generation.log 2>&1
if ! grep -q "^DONE$" $BASE/a5gen/generation.log; then
  echo "FATAL: a5gen generation failed" >> $LOG
  exit 1
fi
NV=$(wc -l < $BASE/sft_data_a5/A5_val.jsonl)
NR=$(wc -l < $BASE/a5gen/records.jsonl)
echo "[rest] a5gen records $NR/$NV at $(date)" >> $LOG
if [ "$NR" -ne "$NV" ]; then echo "FATAL: a5gen records mismatch" >> $LOG; exit 1; fi

echo "[rest] teacher gate scoring start at $(date)" >> $LOG
$PY scripts/eval_a5_gate.py > $BASE/a5gen/gate.log 2>&1
NG=$(wc -l < $BASE/a5gen/gates.jsonl 2>/dev/null || echo 0)
if [ "$NG" -ne "$NV" ]; then echo "FATAL: gates $NG != $NV" >> $LOG; exit 1; fi
echo "[rest] a5gen ALL DONE at $(date)" >> $LOG

# ---- 3. a2tool config2（注入+门控，复用 config1 的 A2 缓存）----
C1=$BASE/stage_cache_a2tool
C2=$BASE/stage_cache_a2tool_gate
mkdir -p $C2
cp $C1/combo_A1.jsonl $C1/combo_RET.json $C1/combo_A2.jsonl $C2/
echo "[rest] a2tool config2 (inject+gate) start at $(date)" >> $LOG
$PY scripts/eval_student_pipeline.py --tag combo --use_retrieval --route_t 0.3 \
  --a2_tool $BASE/tool_cache_val.jsonl --a2_tool_gate \
  --start_stage A3 --cache_dir $C2 \
  --out $BASE/ablation/student_a2tool_gate.jsonl > $BASE/ablation/eval_a2tool_gate.log 2>&1
N2=$(wc -l < $BASE/ablation/student_a2tool_gate.jsonl 2>/dev/null || echo 0)
if [ "$N2" -ne 1858 ]; then echo "FATAL: a2tool_gate n=$N2" >> $LOG; exit 1; fi
echo "[rest] a2tool config2 done at $(date), n=$N2" >> $LOG

$PY scripts/_acc_a2tool.py >> $LOG 2>&1
echo "DONE" >> $LOG
