#!/bin/bash
# 续跑最小实验步骤 5->6->7（训练已完成，A1-A3 已用符号链接指向 t3ret）
set -u
PYTHON=/root/autodl-tmp/envs/soup/bin/python
SCRIPTS=/root/autodl-tmp/scripts
LOG_DIR=/root/autodl-tmp/logs
CHAIN_LOG=$LOG_DIR/minimal_a4deb.log
PERM_OUT=/root/autodl-tmp/student_a4deb_permuted_results.jsonl
ORIG_OUT=/root/autodl-tmp/student_a4deb_orig_results.jsonl
TAG=a4deb
SEED=42
cd $SCRIPTS

log() { echo "$(date): $*" | tee -a $CHAIN_LOG; }
fail() { log "FAIL: $* — 续跑终止。"; exit 1; }

log "[resume] 从步骤5续跑（A1-A3 via symlink -> t3ret，A4=a4deb/final）"

log "[5/7] eval A: permuted 1858 (train-matched layout)..."
$PYTHON -u eval_student_pipeline.py --tag $TAG --seed $SEED --n 1858 \
    --use_retrieval --permute_candidates --out $PERM_OUT \
    > $LOG_DIR/eval_a4deb_permuted.log 2>&1
rc=$?
[ $rc -eq 0 ] || fail "permuted 评测退出码=$rc（见 eval_a4deb_permuted.log）"
np=$(wc -l < $PERM_OUT)
[ "$np" -ge 1800 ] || fail "permuted 结果仅 $np 行"
log "permuted eval done: n=$np acc=$(grep -oE 'top1_acc=[0-9.]+' $LOG_DIR/eval_a4deb_permuted.log | tail -1)"

log "[6/7] eval B: original order 1858..."
$PYTHON -u eval_student_pipeline.py --tag $TAG --seed $SEED --n 1858 \
    --use_retrieval --out $ORIG_OUT \
    > $LOG_DIR/eval_a4deb_orig.log 2>&1
rc=$?
[ $rc -eq 0 ] || fail "orig 评测退出码=$rc（见 eval_a4deb_orig.log）"
no=$(wc -l < $ORIG_OUT)
[ "$no" -ge 1800 ] || fail "orig 结果仅 $no 行"
log "orig eval done: n=$no acc=$(grep -oE 'top1_acc=[0-9.]+' $LOG_DIR/eval_a4deb_orig.log | tail -1)"

log "[7/7] running analyses..."
$PYTHON -u analyze_t3ret_full.py --results $PERM_OUT \
    --label "A4去偏实验 permuted（训练同分布口径）" \
    > $LOG_DIR/analysis_a4deb_permuted.log 2>&1 || log "permuted 分析失败（见日志）"
$PYTHON -u analyze_t3ret_full.py --results $ORIG_OUT \
    --label "A4去偏实验 orig（原始顺序口径）" \
    > $LOG_DIR/analysis_a4deb_orig.log 2>&1 || log "orig 分析失败（见日志）"
log "analyses done"
log "===== minimal experiment ALL DONE ====="
log "对照：旧A4+原始顺序=0.6416；H1看orig报告，H2看permuted vs orig"
