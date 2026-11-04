#!/bin/bash
# 恢复版主控脚本 v2：A2 3ep 重训 → combo(3ep) → 消融 → chain35 → chain4
# 背景：vLLM 孤儿进程占显存导致训练 OOM，watcher 误触发产生垃圾 DONE 标记
# 本脚本串行执行全部环节，无 watcher，避免竞态
BASE=/root/autodl-tmp
PY=$BASE/envs/soup/bin/python
ADB=$BASE/adapters
SEED=42
CACHE=$BASE/stage_cache
ABL=$BASE/ablation
LOG=$BASE/chain_recovery.log
echo "[recovery] v2 started at $(date)" > $LOG

# 0. 清理 1ep 时代过期缓存与垃圾输出
rm -f $CACHE/combo_A2.jsonl $CACHE/combo_A3.jsonl
rm -f $ABL/*.log $ABL/ablation_summary.json $ABL/student_*.jsonl
rm -f $BASE/chain_ablation.log $BASE/chain_retrain_check.log $BASE/chain_test_a5.log
echo "[recovery] cleaned stale caches and garbage outputs" >> $LOG

# 1. A2_v2 续训：从 1ep adapter 再训 2 epoch（共 3 epochs，省 ~10h）
echo "[recovery] continuing A2_v2 1ep -> 3ep (2 more epochs) at $(date)" >> $LOG
cd $BASE
$PY scripts/train_qlora.py --agent A2 --data_dir $BASE/sft_data_t3_retrieval_v2 \
  --tag A2_v2_3ep --epochs 2 \
  --init_adapter $ADB/A2_A2_v2_seed42/final > $BASE/train_A2_v2_3ep.log 2>&1
grep -a "train_loss" $BASE/train_A2_v2_3ep.log | tail -1 >> $LOG
echo "[recovery] A2 3ep (1+2 resumed) training done at $(date)" >> $LOG

# 1b. 验证 adapter 产物
if [ ! -d $ADB/A2_A2_v2_3ep_seed${SEED} ]; then
  echo "[recovery] FATAL: adapter dir missing after training" >> $LOG
  exit 1
fi

# 2. 重指向 A2_combo 软链接
rm -f $ADB/A2_combo_seed${SEED}
ln -s $ADB/A2_A2_v2_3ep_seed${SEED} $ADB/A2_combo_seed${SEED}
echo "[recovery] A2_combo -> A2_A2_v2_3ep_seed${SEED}" >> $LOG

# 3. 重跑 combo 评测（SC=5；复用 A1/检索缓存，A2/A3/A4 重跑）
echo "[recovery] rerun combo eval (3ep A2, SC5) at $(date)" >> $LOG
cd $BASE
$PY scripts/eval_student_pipeline.py \
  --tag combo --use_retrieval --a4_sc 5 --route_t 0.3 \
  --cache_dir $CACHE \
  --out $BASE/student_combo_dev_results.jsonl > $BASE/eval_combo_dev.log 2>&1
grep -iE "top1_acc" $BASE/eval_combo_dev.log | tail -1 >> $LOG
echo "[recovery] combo(3ep) done at $(date)" >> $LOG

if [ ! -s $BASE/student_combo_dev_results.jsonl ]; then
  echo "[recovery] FATAL: combo results empty/missing" >> $LOG
  exit 1
fi

# 4. w/o A4 后处理（基于新 combo 结果）
echo "[recovery] >>> woA4 at $(date)" >> $LOG
cd $BASE
$PY scripts/ablation_wo_a4.py 2>&1 | tee $ABL/eval_woA4.log | grep -E '\[woA4\]' >> $LOG

# 5. 组件消融（A4 单次贪心，比 SC=5 快 5 倍）
run_abl() {
  local name=$1; shift
  echo "[recovery] >>> $name at $(date)" >> $LOG
  cd $BASE
  $PY scripts/eval_student_pipeline.py \
    --tag combo --use_retrieval --route_t 0.3 \
    --cache_dir $CACHE \
    --out $ABL/student_${name}.jsonl "$@" > $ABL/eval_${name}.log 2>&1
  grep -iE 'top1_acc' $ABL/eval_${name}.log | tail -1 >> $LOG
}

run_abl full_single --start_stage A4
run_abl woA3 --start_stage A4 --drop A3
run_abl woA2 --start_stage A3 --drop A2
run_abl woA1 --start_stage A2 --drop A1

echo "[recovery] >>> woRET at $(date)" >> $LOG
cd $BASE
$PY scripts/eval_student_pipeline.py \
  --tag combo --route_t 0.3 --start_stage A2 \
  --cache_dir $CACHE \
  --out $ABL/student_woRET.jsonl > $ABL/eval_woRET.log 2>&1
grep -iE 'top1_acc' $ABL/eval_woRET.log | tail -1 >> $LOG

# 6. 汇总
cd $BASE
$PY - <<'PYEOF' >> $LOG
import json, re
BASE = "/root/autodl-tmp"
ABL = f"{BASE}/ablation"
rows = []
m = re.search(r"top1_acc=([\d.]+)", open(f"{BASE}/eval_combo_dev.log").read())
rows.append(("Full (SC5, 3ep A2)", m.group(1) if m else "?"))
for name in ["full_single", "woA3", "woA2", "woA1", "woRET"]:
    m2 = re.search(r"top1_acc=([\d.]+)", open(f"{ABL}/eval_{name}.log").read())
    rows.append((name, m2.group(1) if m2 else "?"))
m3 = re.search(r"acc=([\d.]+)", open(f"{ABL}/eval_woA4.log").read())
rows.append(("woA4", m3.group(1) if m3 else "?"))
print("--- ablation summary (3ep A2) ---")
for k, v in rows:
    print(f"{k:24s} {v}")
json.dump({k: v for k, v in rows}, open(f"{ABL}/ablation_summary.json", "w"), indent=2)
PYEOF

echo "[recovery] ablations ALL DONE at $(date)" >> $LOG
echo "DONE" > $BASE/chain_ablation.log

# 7. 修复 chain35/chain4 的 cd bug（相对路径导致秒败）
grep -q '^cd $BASE$' $BASE/_chain_retrain_check.sh || sed -i '/ablations done at/a cd $BASE' $BASE/_chain_retrain_check.sh
grep -q '^cd $BASE$' $BASE/_chain_test_a5.sh || sed -i '/retrain check done at/a cd $BASE' $BASE/_chain_test_a5.sh

# 8. 检索器重训补强（chain35 逻辑，约 3.5h）
echo "[recovery] starting chain35 (retriever retrain check)" >> $LOG
bash $BASE/_chain_retrain_check.sh >> $BASE/chain_retrain_check_outer.log 2>&1
echo "[recovery] chain35 done at $(date)" >> $LOG

# 9. test 评测 + A5 训练（chain4 逻辑）
echo "[recovery] starting chain4 (test eval + A5 training)" >> $LOG
bash $BASE/_chain_test_a5.sh >> $BASE/chain_test_a5_outer.log 2>&1
echo "[recovery] chain4 done at $(date)" >> $LOG
echo "[recovery] ALL STAGES COMPLETE at $(date)" >> $LOG
