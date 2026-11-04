#!/bin/bash
# chain3: combo dev 评测完成后，顺序执行组件消融（推理时去除），汇总准确率
BASE=/root/autodl-tmp
PY=$BASE/envs/soup/bin/python
CACHE=$BASE/stage_cache
ABL=$BASE/ablation
LOG=$BASE/chain_ablation.log
mkdir -p $ABL
echo "[chain3] started at $(date)" > $LOG

# 等 chain2 DONE
while true; do
  if grep -q "^DONE$" $BASE/chain_combo_a5.log 2>/dev/null; then
    echo "[chain3] combo done, starting ablations at $(date)" >> $LOG
    break
  fi
  sleep 120
done

run_abl() {  # name  extra args...
  local name=$1; shift
  echo "[chain3] >>> $name at $(date)" >> $LOG
  $PY scripts/eval_student_pipeline.py \
    --tag combo --use_retrieval --route_t 0.3 \
    --cache_dir $CACHE \
    --out $ABL/student_${name}.jsonl "$@" > $ABL/eval_${name}.log 2>&1
  grep -iE 'top1_acc' $ABL/eval_${name}.log | tail -1 >> $LOG
}

# 顺序很重要：靠后的运行会覆盖 combo_A2/combo_A3 阶段缓存
run_abl full_single --start_stage A4
run_abl woA3 --start_stage A4 --drop A3

# w/o A4：纯后处理，必须在 A2 缓存被覆盖前运行
echo "[chain3] >>> woA4 (post-processing) at $(date)" >> $LOG
$PY scripts/ablation_wo_a4.py 2>&1 | tee $ABL/eval_woA4.log | grep -E '\[woA4\]' >> $LOG

run_abl woA2 --start_stage A3 --drop A2
run_abl woA1 --start_stage A2 --drop A1

# w/o 检索器：不传 --use_retrieval
echo "[chain3] >>> woRET at $(date)" >> $LOG
$PY scripts/eval_student_pipeline.py \
  --tag combo --route_t 0.3 --start_stage A2 \
  --cache_dir $CACHE \
  --out $ABL/student_woRET.jsonl > $ABL/eval_woRET.log 2>&1
grep -iE 'top1_acc' $ABL/eval_woRET.log | tail -1 >> $LOG

# 汇总
$PY - <<'PYEOF' >> $LOG
import json, re, os
BASE = "/root/autodl-tmp"
ABL = f"{BASE}/ablation"
rows = []
# combo SC5
m = re.search(r"top1_acc=([\d.]+)", open(f"{BASE}/eval_combo_dev.log").read())
rows.append(("Full (SC5)", m.group(1) if m else "?"))
for name in ["full_single", "woA3", "woA2", "woA1", "woRET"]:
    p = f"{ABL}/eval_{name}.log"
    m = re.search(r"top1_acc=([\d.]+)", open(p).read())
    rows.append((name, m.group(1) if m else "?"))
m = re.search(r"acc=([\d.]+)", open(f"{ABL}/eval_woA4.log").read())
rows.append(("woA4", m.group(1) if m else "?"))
print("--- ablation summary ---")
for k, v in rows:
    print(f"{k:16s} {v}")
json.dump({k: v for k, v in rows}, open(f"{ABL}/ablation_summary.json", "w"), indent=2)
PYEOF

echo "[chain3] ALL DONE at $(date)" >> $LOG
echo "DONE" >> $LOG
