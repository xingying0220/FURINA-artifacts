#!/bin/bash
# A2_v2 3-epoch 重训 + combo 重跑 + 消融（替换被 kill 的 chain3）
# 触发条件：chain2 combo 评测写完 DONE
BASE=/root/autodl-tmp
PY=$BASE/envs/soup/bin/python
ADB=$BASE/adapters
SEED=42
CACHE=$BASE/stage_cache
ABL=$BASE/ablation
LOG=$BASE/chain_a2v2_3ep.log
echo "[a2v2-3ep] started at $(date)" > $LOG

# 1. 等 chain2 combo 评测完成
while ! grep -q "^DONE$" $BASE/chain_combo_a5.log 2>/dev/null; do sleep 120; done
echo "[a2v2-3ep] combo(1ep) done at $(date)" >> $LOG

# 2. 备份 1-epoch 结果
cp $BASE/student_combo_dev_results.jsonl $BASE/student_combo_1ep_results.jsonl
cp $BASE/eval_combo_dev.log $BASE/eval_combo_1ep.log
grep -iE "top1_acc" $BASE/eval_combo_1ep.log | tail -1 >> $LOG

# 3. 重训 A2_v2 到 3 epoch（用新 tag 避免覆盖 1ep adapter）
echo "[a2v2-3ep] retraining A2_v2 3ep at $(date)" >> $LOG
cd $BASE
$PY scripts/train_qlora.py --agent A2 --data_dir $BASE/sft_data_t3_retrieval_v2 \
  --tag A2_v2_3ep --epochs 3 > $BASE/train_A2_v2_3ep.log 2>&1
grep -a "train_loss" $BASE/train_A2_v2_3ep.log | tail -1 >> $LOG
echo "[a2v2-3ep] A2 3ep training done at $(date)" >> $LOG

# 4. 重指向 A2_combo 软链接到 3ep adapter
rm -f $ADB/A2_combo_seed${SEED}
ln -s $ADB/A2_A2_v2_3ep_seed${SEED} $ADB/A2_combo_seed${SEED}
echo "[a2v2-3ep] A2_combo -> A2_A2_v2_3ep_seed${SEED}" >> $LOG

# 5. 重跑 combo 评测（复用 A1/检索缓存，重跑 A2/A3/A4）
echo "[a2v2-3ep] rerun combo eval (3ep A2) at $(date)" >> $LOG
$PY scripts/eval_student_pipeline.py \
  --tag combo --use_retrieval --a4_sc 5 --route_t 0.3 \
  --cache_dir $CACHE \
  --out $BASE/student_combo_dev_results.jsonl > $BASE/eval_combo_dev.log 2>&1
grep -iE "top1_acc" $BASE/eval_combo_dev.log | tail -1 >> $LOG
echo "[a2v2-3ep] combo(3ep) done at $(date)" >> $LOG

# 6. 接消融（chain3 逻辑）
echo "[a2v2-3ep] starting ablations at $(date)" >> $LOG
cd $BASE
run_abl() {
  local name=$1; shift
  echo "[a2v2-3ep] >>> $name at $(date)" >> $LOG
  $PY scripts/eval_student_pipeline.py \
    --tag combo --use_retrieval --route_t 0.3 \
    --cache_dir $CACHE \
    --out $ABL/student_${name}.jsonl "$@" > $ABL/eval_${name}.log 2>&1
  grep -iE 'top1_acc' $ABL/eval_${name}.log | tail -1 >> $LOG
}

run_abl full_single --start_stage A4
run_abl woA3 --start_stage A4 --drop A3

# w/o A4 后处理（A2 缓存被覆盖前运行）
echo "[a2v2-3ep] >>> woA4 at $(date)" >> $LOG
$PY scripts/ablation_wo_a4.py 2>&1 | tee $ABL/eval_woA4.log | grep -E '\[woA4\]' >> $LOG

run_abl woA2 --start_stage A3 --drop A2
run_abl woA1 --start_stage A2 --drop A1

# w/o 检索器
echo "[a2v2-3ep] >>> woRET at $(date)" >> $LOG
$PY scripts/eval_student_pipeline.py \
  --tag combo --route_t 0.3 --start_stage A2 \
  --cache_dir $CACHE \
  --out $ABL/student_woRET.jsonl > $ABL/eval_woRET.log 2>&1
grep -iE 'top1_acc' $ABL/eval_woRET.log | tail -1 >> $LOG

# 汇总
$PY - <<'PYEOF' >> $LOG
import json, re
BASE = "/root/autodl-tmp"
ABL = f"{BASE}/ablation"
rows = []
m = re.search(r"top1_acc=([\d.]+)", open(f"{BASE}/eval_combo_dev.log").read())
rows.append(("Full (SC5, 3ep A2)", m.group(1) if m else "?"))
for name in ["full_single", "woA3", "woA2", "woA1", "woRET"]:
    p = f"{ABL}/eval_{name}.log"
    m = re.search(r"top1_acc=([\d.]+)", open(p).read())
    rows.append((name, m.group(1) if m else "?"))
m = re.search(r"acc=([\d.]+)", open(f"{ABL}/eval_woA4.log").read())
rows.append(("woA4", m.group(1) if m else "?"))
print("--- ablation summary (3ep A2) ---")
for k, v in rows:
    print(f"{k:24s} {v}")
json.dump({k: v for k, v in rows}, open(f"{ABL}/ablation_summary.json", "w"), indent=2)
PYEOF

echo "[a2v2-3ep] ALL DONE at $(date)" >> $LOG
echo "DONE" >> $LOG
# 通知 chain35/chain4（它们等 chain_ablation.log 的 DONE）
echo "DONE" > $BASE/chain_ablation.log
