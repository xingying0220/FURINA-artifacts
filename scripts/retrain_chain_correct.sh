#!/bin/bash
# ============================================================
# 错题过滤重训链（tag=t3retc）
#
# 背景：t3ret 训练集 14164 条中 5115 条（36%）target 是教师答错轨迹，
#       本链只用教师 gold_agreement=true 的轨迹重训 A2/A3/A4。
#
# 流程：
#   1. 过滤教师轨迹 -> teacher_trajectories_t3ret_correct.jsonl
#   2. prepare_sft_data_t3.py（带检索重生成 SFT）-> sft_data_t3ret_correct/
#   3. 复用 A1_t3ret（A1 不接触检索；画像质量与最终裁决对错独立）
#   4. 依次训练 A2 -> A3 -> A4（每阶段失败即停止，不继续）
#
# 由 wait_a4_then_retrain_correct.sh 在 A5 训完、GPU 释放后调用；
# 也可手动执行：bash /root/autodl-tmp/scripts/retrain_chain_correct.sh
# ============================================================
set -u

PYTHON=/root/autodl-tmp/envs/soup/bin/python
SCRIPTS=/root/autodl-tmp/scripts
ADAPTER_BASE=/root/autodl-tmp/adapters

SRC_TRAJ=/root/autodl-tmp/teacher_trajectories_t3_retrieval.jsonl
CORR_TRAJ=/root/autodl-tmp/teacher_trajectories_t3ret_correct.jsonl
SFT_DIR=/root/autodl-tmp/sft_data_t3ret_correct

TAG=t3retc          # 新 adapter tag（correct）
SRC_TAG=t3ret       # 复用 A1 的来源 tag
SEED=42
MAXLEN=2048
EPOCHS=3

LOG_DIR=/root/autodl-tmp/logs
CHAIN_LOG=$LOG_DIR/retrain_correct_chain.log

cd $SCRIPTS

log() { echo "$(date): $*" | tee -a $CHAIN_LOG; }
fail() { log "FAIL: $* — 链路终止。"; exit 1; }

log "===== retrain chain (correct-only) started ====="

# ---------- 1. 过滤教师轨迹 ----------
log "[1/6] filtering teacher trajectories (gold_agreement=true)..."
$PYTHON -u filter_correct_traj.py --src $SRC_TRAJ --out $CORR_TRAJ \
    > $LOG_DIR/filter_correct_traj.log 2>&1 \
    || fail "轨迹过滤失败（见 filter_correct_traj.log）"
grep -q FILTER_DONE $LOG_DIR/filter_correct_traj.log \
    || fail "过滤未完成（见 filter_correct_traj.log）"
log "filter done: $(grep '保留(答对)' $LOG_DIR/filter_correct_traj.log)"

# ---------- 2. 重生成 SFT（含检索注入） ----------
log "[2/6] rebuilding SFT data with retrieval..."
$PYTHON -u prepare_sft_data_t3.py \
    --traj $CORR_TRAJ \
    --use_retrieval \
    --out_dir $SFT_DIR \
    > $LOG_DIR/prepare_sft_t3retc.log 2>&1 \
    || fail "SFT 生成失败（见 prepare_sft_t3retc.log）"
log "SFT generation command returned"

# ---------- 3. 数据完整性校验 ----------
log "[3/6] verifying SFT files..."
for a in A2 A3 A4; do
    tr=$SFT_DIR/${a}_train.jsonl
    va=$SFT_DIR/${a}_val.jsonl
    [ -s "$tr" ] || fail "$a train 缺失/为空"
    [ -s "$va" ] || fail "$a val 缺失/为空"
    ntr=$(wc -l < "$tr")
    nva=$(wc -l < "$va")
    [ "$ntr" -ge 7000 ] || fail "$a train 仅 $ntr 行（<7000）"
    [ "$nva" -ge 200 ] || fail "$a val 仅 $nva 行（<200）"
    log "  $a: train=$ntr val=$nva"
done

# ---------- 4. 复用 A1 ----------
log "[4/6] reusing A1_${SRC_TAG} (profiler: no retrieval, independent of arbitration correctness)..."
if [ ! -d "$ADAPTER_BASE/A1_${TAG}_seed${SEED}" ]; then
    cp -r "$ADAPTER_BASE/A1_${SRC_TAG}_seed${SEED}" "$ADAPTER_BASE/A1_${TAG}_seed${SEED}" \
        || fail "复制 A1 adapter 失败"
    log "  copied A1_${SRC_TAG}_seed${SEED} -> A1_${TAG}_seed${SEED}"
else
    log "  A1_${TAG}_seed${SEED} 已存在，跳过"
fi

# ---------- 5/6. 训练 A2 -> A3 ----------
for a in A2 A3; do
    log "[5/6] training $a (tag=$TAG max_length=$MAXLEN epochs=$EPOCHS)..."
    $PYTHON -u train_qlora.py \
        --agent $a --data_dir $SFT_DIR --tag $TAG --seed $SEED \
        --epochs $EPOCHS --max_length $MAXLEN \
        > $LOG_DIR/train_${a}_${TAG}.log 2>&1
    rc=$?
    [ $rc -eq 0 ] || fail "$a 训练退出码=$rc（见 train_${a}_${TAG}.log）"
    log "  $a done"
done

# ---------- 6. 训练 A4 ----------
log "[6/6] training A4 (tag=$TAG max_length=$MAXLEN epochs=$EPOCHS)..."
$PYTHON -u train_qlora.py \
    --agent A4 --data_dir $SFT_DIR --tag $TAG --seed $SEED \
    --epochs $EPOCHS --max_length $MAXLEN \
    > $LOG_DIR/train_A4_${TAG}.log 2>&1
rc=$?
[ $rc -eq 0 ] || fail "A4 训练退出码=$rc（见 train_A4_${TAG}.log）"
log "A4 done"

log "===== retrain chain (correct-only) ALL DONE ====="
log "下一步：eval_student_pipeline.py --tag $TAG --use_retrieval（需手动/另起守候）"
