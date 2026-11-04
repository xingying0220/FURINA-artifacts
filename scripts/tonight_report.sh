#!/bin/bash
# 今晚快报链：等评测A落盘 -> permuted全量分析 -> orig 600题子集评测 -> 双口径配对快报
# （评测B剩余958题明天用 --n 1858 --out 同文件 断点续跑补全）
set -u
PYTHON=/root/autodl-tmp/envs/soup/bin/python
SCRIPTS=/root/autodl-tmp/scripts
LOG_DIR=/root/autodl-tmp/logs
CHAIN_LOG=$LOG_DIR/tonight_report.log
PERM_OUT=/root/autodl-tmp/student_a4deb_permuted_results.jsonl
ORIG600=/root/autodl-tmp/student_a4deb_orig600_results.jsonl
TAG=a4deb
SEED=42
cd $SCRIPTS

log() { echo "$(date): $*" | tee -a $CHAIN_LOG; }

log "[wait] 等待评测A(permuted全量)落盘 >=1800 行..."
while true; do
  n=$(wc -l < $PERM_OUT 2>/dev/null || echo 0)
  if [ "$n" -ge 1800 ]; then break; fi
  sleep 120
done
log "评测A落盘: $n 行"

log "[A-rep] permuted 全量分析..."
$PYTHON analyze_t3ret_full.py --results $PERM_OUT \
    --label "A4去偏实验 permuted 全量(训练同分布口径)" \
    > $LOG_DIR/analysis_a4deb_permuted.log 2>&1 || log "WARN permuted 分析失败(见 analysis_a4deb_permuted.log)"

log "[B1] orig 600题子集评测启动 (seed42 shuffle 前600, 与全量前600一致)..."
$PYTHON -u eval_student_pipeline.py --tag $TAG --seed $SEED --n 600 \
    --use_retrieval --out $ORIG600 \
    > $LOG_DIR/eval_a4deb_orig600.log 2>&1
rc=$?
if [ $rc -ne 0 ]; then log "FAIL orig600 退出码=$rc (见 eval_a4deb_orig600.log)"; exit 1; fi
log "orig600 done: $(wc -l < $ORIG600) 行"

log "[B1-rep] orig600 分析..."
$PYTHON analyze_t3ret_full.py --results $ORIG600 \
    --label "A4去偏实验 orig 600子集(原始顺序口径)" \
    > $LOG_DIR/analysis_a4deb_orig600.log 2>&1 || log "WARN orig600 分析失败"

log "[B2] 配对 McNemar 快报..."
$PYTHON _pair_fast.py --perm $PERM_OUT --orig $ORIG600 | tee $LOG_DIR/pair_fast_report.txt

log "===== TONIGHT REPORT DONE ====="
