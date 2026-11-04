#!/bin/bash
# chain35: 检索器重训补强 —— 400 题子集上对比
#   acc1: 推理时消融 w/o RET（combo LoRA, 无检索输入）
#   acc2: 重训式消融（A2_nr/A4_nr 用400题无检索数据1epoch, 无检索输入）
# 结论方向一致即证明推理时消融的结论不被分布偏移推翻。
BASE=/root/autodl-tmp
PY=$BASE/envs/soup/bin/python
ADB=$BASE/adapters
SEED=42
LOG=$BASE/chain_retrain_check.log
ABL=$BASE/ablation
NRDIR=$BASE/sft_nr_400
mkdir -p $ABL
echo "[chain35] started at $(date)" > $LOG

while ! grep -q "^DONE$" $BASE/chain_ablation.log 2>/dev/null; do sleep 120; done
echo "[chain35] ablations done at $(date)" >> $LOG
cd $BASE

# ---- rebuild: 主 stage_cache 的 combo_A2/A3 已被 woA1/woA2/woRET 消融覆盖，先用干净备份重建 A3 ----
echo "[chain35] >>> rebuild clean A3 (stage_cache_full) at $(date)" >> $LOG
$PY scripts/eval_student_pipeline.py --tag combo --use_retrieval --route_t 0.3 \
  --start_stage A3 --stop_stage A3 --cache_dir $BASE/stage_cache_full \
  --out $ABL/_rebuild_discard.jsonl > $ABL/eval_rebuild_a3.log 2>&1
echo "[chain35] rebuild done at $(date)" >> $LOG

# ---- a3route: 分段路由（A4-only，干净缓存）----
# 唯一最高票段省略 A3 报告，零票/并列段保留；期望 val acc≈0.715
echo "[chain35] >>> a3route (A4-only, --a3_route votes) at $(date)" >> $LOG
$PY scripts/eval_student_pipeline.py --tag combo --use_retrieval --route_t 0.3 \
  --a3_route votes --start_stage A4 --cache_dir $BASE/stage_cache_full \
  --out $ABL/student_a3route.jsonl > $ABL/eval_a3route.log 2>&1
grep -iE 'top1_acc' $ABL/eval_a3route.log | tail -1 >> $LOG

# ---- a2guard: A2 引用校验 guard（A4-only，幻觉 fail 程序化降级）----
echo "[chain35] >>> a2guard (A4-only, guard cache) at $(date)" >> $LOG
$PY scripts/_make_guard_cache.py > $ABL/guard_cache.log 2>&1
tail -8 $ABL/guard_cache.log >> $LOG
$PY scripts/eval_student_pipeline.py --tag combo --use_retrieval --route_t 0.3 \
  --start_stage A4 --cache_dir $BASE/stage_cache_guard \
  --out $ABL/student_a2guard.jsonl > $ABL/eval_a2guard.log 2>&1
grep -iE 'top1_acc' $ABL/eval_a2guard.log | tail -1 >> $LOG

# ---- woA2_a3route: 无A2 + 分段路由（A4-only，woA2 变体 A3 缓存）----
echo "[chain35] >>> woA2_a3route at $(date)" >> $LOG
$PY scripts/eval_student_pipeline.py --tag combo --use_retrieval --route_t 0.3 \
  --drop A2 --a3_route votes --start_stage A4 --cache_dir $BASE/stage_cache_woA2 \
  --out $ABL/student_woA2_a3route.jsonl > $ABL/eval_woA2_a3route.log 2>&1
grep -iE 'top1_acc' $ABL/eval_woA2_a3route.log | tail -1 >> $LOG

# ---- guard_a3route: guard + 分段路由（A4-only）----
echo "[chain35] >>> guard_a3route at $(date)" >> $LOG
$PY scripts/eval_student_pipeline.py --tag combo --use_retrieval --route_t 0.3 \
  --a3_route votes --start_stage A4 --cache_dir $BASE/stage_cache_guard \
  --out $ABL/student_guard_a3route.jsonl > $ABL/eval_guard_a3route.log 2>&1
grep -iE 'top1_acc' $ABL/eval_guard_a3route.log | tail -1 >> $LOG

# ---- 0. 固定400题子集：val_payloads shuffle(seed42) 前400，抽对应教师轨迹 ----
$PY - <<'PYEOF'
import json, random
items = [json.loads(l) for l in open("/root/autodl-tmp/val_payloads.jsonl", encoding="utf-8")]
random.Random(42).shuffle(items)
sel = {str(x["QuestionId"]) for x in items[:400]}
traj = []
for line in open("/root/autodl-tmp/teacher_val_trajectories.jsonl", encoding="utf-8"):
    r = json.loads(line)
    if str(r.get("QuestionId")) in sel:
        traj.append(line)
with open("/root/autodl-tmp/val_traj_400.jsonl", "w", encoding="utf-8") as f:
    f.writelines(traj)
print("traj subset:", len(traj))
PYEOF

# ---- 1. acc1: 推理时 w/o RET（400题，全流水线无检索）----
echo "[chain35] acc1 inference-time woRET at $(date)" >> $LOG
$PY scripts/eval_student_pipeline.py --tag combo --route_t 0.3 --n 400 \
  --out $ABL/student_woRET_400.jsonl > $ABL/eval_woRET_400.log 2>&1
grep -iE 'top1_acc' $ABL/eval_woRET_400.log | tail -1 >> $LOG

# ---- 2. 构造无检索 SFT 数据（400题，票数+route_target）----
echo "[chain35] building nr SFT data at $(date)" >> $LOG
$PY scripts/prepare_sft_data_t3.py --traj $BASE/val_traj_400.jsonl --limit 400 \
  --a4_votes --a4_route_target --out_dir $NRDIR > $BASE/prepare_nr_400.log 2>&1
wc -l $NRDIR/A2_train.jsonl $NRDIR/A4_train.jsonl >> $LOG

# ---- 3. 重训 A2_nr / A4_nr（1 epoch）----
for AG in A2 A4; do
  echo "[chain35] training ${AG}_nr at $(date)" >> $LOG
  $PY scripts/train_qlora.py --agent $AG --data_dir $NRDIR \
    --tag ${AG}_nr --epochs 1 > $BASE/train_${AG}_nr.log 2>&1
done

# ---- 4. c400 软链接: A1/A3=t3ret, A2=A2_nr, A4=A4_nr ----
declare -A SRC=( [A1]=A1_t3ret_seed${SEED} [A2]=A2_A2_nr_seed${SEED} \
                 [A3]=A3_t3ret_seed${SEED} [A4]=A4_A4_nr_seed${SEED} )
for A in A1 A2 A3 A4; do
  LINK=$ADB/${A}_c400_seed${SEED}
  rm -f "$LINK"
  ln -s "$ADB/${SRC[$A]}" "$LINK"
done

# ---- 5. acc2: 重训式消融（400题无检索）----
echo "[chain35] acc2 retrained woRET at $(date)" >> $LOG
$PY scripts/eval_student_pipeline.py --tag c400 --route_t 0.3 --n 400 \
  --out $ABL/student_retrained_400.jsonl > $ABL/eval_retrained_400.log 2>&1
grep -iE 'top1_acc' $ABL/eval_retrained_400.log | tail -1 >> $LOG

echo "[chain35] DONE at $(date)" >> $LOG
echo "DONE" >> $LOG
