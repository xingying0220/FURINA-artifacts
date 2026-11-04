#!/bin/bash
# ============================================================
# 最小实验：错题过滤 + 位置去偏，仅重训 A4，随后双口径评测对比
#
# 假设检验：
#   H1（过滤有效）：新A4 + 原始顺序 acc > 0.6416（旧A4基线）
#   H2（去偏有效）：新A4 + permuted acc >= 新A4 + 原始顺序 acc
#
# 流程（每步失败即终止，不继续）：
#   1. 过滤教师轨迹（gold_agreement=true）
#   2. 构建去偏 A4 SFT（候选 permute + 全块字母重映射）
#   3. 数据校验
#   4. 训练 A4（tag=a4deb）
#   5. 评测 A：permuted 1858 题（训练同分布口径）
#   6. 评测 B：原始顺序 1858 题
#   7. 双份分析报告
#
# 手动执行：bash /root/autodl-tmp/scripts/minimal_a4deb.sh
# ============================================================
set -u

PYTHON=/root/autodl-tmp/envs/soup/bin/python
SCRIPTS=/root/autodl-tmp/scripts
ADAPTER_BASE=/root/autodl-tmp/adapters

SRC_TRAJ=/root/autodl-tmp/teacher_trajectories_t3_retrieval.jsonl
CORR_TRAJ=/root/autodl-tmp/teacher_trajectories_t3ret_correct.jsonl
SFT_DIR=/root/autodl-tmp/sft_data_a4deb

TAG=a4deb
SEED=42
MAXLEN=2048
EPOCHS=3

PERM_OUT=/root/autodl-tmp/student_a4deb_permuted_results.jsonl
ORIG_OUT=/root/autodl-tmp/student_a4deb_orig_results.jsonl

LOG_DIR=/root/autodl-tmp/logs
CHAIN_LOG=$LOG_DIR/minimal_a4deb.log

cd $SCRIPTS

log() { echo "$(date): $*" | tee -a $CHAIN_LOG; }
fail() { log "FAIL: $* — 实验终止。"; exit 1; }

log "===== minimal experiment (filter + debias, A4-only) started ====="

# ---------- 1. 过滤教师轨迹 ----------
log "[1/7] filtering teacher trajectories (gold_agreement=true)..."
$PYTHON -u filter_correct_traj.py --src $SRC_TRAJ --out $CORR_TRAJ \
    > $LOG_DIR/filter_correct_traj.log 2>&1 \
    || fail "轨迹过滤失败（见 filter_correct_traj.log）"
grep -q FILTER_DONE $LOG_DIR/filter_correct_traj.log \
    || fail "过滤未完成（见 filter_correct_traj.log）"
log "filter done: $(grep '保留(答对)' $LOG_DIR/filter_correct_traj.log)"

# ---------- 2. 构建去偏 A4 SFT ----------
log "[2/7] building debiased A4 SFT..."
$PYTHON -u build_a4_debias.py \
    --src_dir /root/autodl-tmp/sft_data_t3_retrieval \
    --correct_traj $CORR_TRAJ \
    --out_dir $SFT_DIR \
    --seed $SEED \
    > $LOG_DIR/build_a4deb.log 2>&1 \
    || fail "去偏 SFT 构建失败（见 build_a4deb.log）"
grep -q BUILD_A4DEB_DONE $LOG_DIR/build_a4deb.log \
    || fail "去偏构建未完成（见 build_a4deb.log）"
log "build done: $(grep -E '^\[train\]|^\[val\]' $LOG_DIR/build_a4deb.log | tr '\n' ' ')"

# ---------- 3. 数据校验 ----------
log "[3/7] verifying SFT files..."
for sp in train val; do
    p=$SFT_DIR/A4_$sp.jsonl
    [ -s "$p" ] || fail "A4_$sp 缺失/为空"
done
ntr=$(wc -l < $SFT_DIR/A4_train.jsonl)
nva=$(wc -l < $SFT_DIR/A4_val.jsonl)
[ "$ntr" -ge 6000 ] || fail "A4 train 仅 $ntr 行（<6000）"
[ "$nva" -ge 200 ] || fail "A4 val 仅 $nva 行（<200）"
log "A4: train=$ntr val=$nva"

# A1/A2/A3 复用 t3ret（本实验只重训 A4）
for a in A1 A2 A3; do
    d=$ADAPTER_BASE/${a}_t3ret_seed${SEED}
    [ -f "$d/final/adapter_model.safetensors" ] || fail "$a t3ret adapter 缺失: $d"
done
log "A1/A2/A3 adapters (t3ret) present — reused"

# ---------- 4. 训练 A4 ----------
log "[4/7] training A4 (tag=$TAG max_length=$MAXLEN epochs=$EPOCHS)..."
$PYTHON -u train_qlora.py \
    --agent A4 --data_dir $SFT_DIR --tag $TAG --seed $SEED \
    --epochs $EPOCHS --max_length $MAXLEN \
    > $LOG_DIR/train_A4_${TAG}.log 2>&1
rc=$?
[ $rc -eq 0 ] || fail "A4 训练退出码=$rc（见 train_A4_${TAG}.log）"
[ -f "$ADAPTER_BASE/A4_${TAG}_seed${SEED}/final/adapter_model.safetensors" ] \
    || fail "A4 final adapter 未生成"
log "A4 training done"

# ---------- 5. 评测 A：permuted ----------
log "[5/7] eval A: permuted 1858 (train-matched layout)..."
$PYTHON -u eval_student_pipeline.py \
    --tag $TAG --seed $SEED --n 1858 \
    --use_retrieval --permute_candidates \
    --out $PERM_OUT \
    > $LOG_DIR/eval_a4deb_permuted.log 2>&1
rc=$?
[ $rc -eq 0 ] || fail "permuted 评测退出码=$rc（见 eval_a4deb_permuted.log）"
np=$(wc -l < $PERM_OUT)
[ "$np" -ge 1800 ] || fail "permuted 结果仅 $np 行"
log "permuted eval done: n=$np acc=$(grep -oE 'top1_acc=[0-9.]+' $LOG_DIR/eval_a4deb_permuted.log | tail -1)"

# ---------- 6. 评测 B：原始顺序 ----------
log "[6/7] eval B: original order 1858..."
$PYTHON -u eval_student_pipeline.py \
    --tag $TAG --seed $SEED --n 1858 \
    --use_retrieval \
    --out $ORIG_OUT \
    > $LOG_DIR/eval_a4deb_orig.log 2>&1
rc=$?
[ $rc -eq 0 ] || fail "orig 评测退出码=$rc（见 eval_a4deb_orig.log）"
no=$(wc -l < $ORIG_OUT)
[ "$no" -ge 1800 ] || fail "orig 结果仅 $no 行"
log "orig eval done: n=$no acc=$(grep -oE 'top1_acc=[0-9.]+' $LOG_DIR/eval_a4deb_orig.log | tail -1)"

# ---------- 7. 双份分析 ----------
log "[7/7] running analyses..."
$PYTHON -u analyze_t3ret_full.py \
    --results $PERM_OUT --label "A4去偏实验 permuted（训练同分布口径）" \
    > $LOG_DIR/analysis_a4deb_permuted.log 2>&1 \
    || log "permuted 分析失败（见日志）"
$PYTHON -u analyze_t3ret_full.py \
    --results $ORIG_OUT --label "A4去偏实验 orig（原始顺序口径）" \
    > $LOG_DIR/analysis_a4deb_orig.log 2>&1 \
    || log "orig 分析失败（见日志）"
log "analyses done"

log "===== minimal experiment ALL DONE ====="
log "对照：旧A4+原始顺序=0.6416；H1看orig报告，H2看permuted vs orig"
