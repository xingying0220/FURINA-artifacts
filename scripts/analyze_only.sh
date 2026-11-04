#!/bin/bash
# 仅分析收尾：等评测A(permuted全量)落盘 -> 跑 permuted 分析 -> 结束（不跑任何新评测）
set -u
PYTHON=/root/autodl-tmp/envs/soup/bin/python
SCRIPTS=/root/autodl-tmp/scripts
LOG_DIR=/root/autodl-tmp/logs
CHAIN_LOG=$LOG_DIR/tonight_report.log
PERM_OUT=/root/autodl-tmp/student_a4deb_permuted_results.jsonl
cd $SCRIPTS

log() { echo "$(date): $*" | tee -a $CHAIN_LOG; }

log "[analyze-only] 等待评测A落盘 >=1800 行（orig600 已按用户要求取消）..."
while true; do
  n=$(wc -l < $PERM_OUT 2>/dev/null || echo 0)
  if [ "$n" -ge 1800 ]; then break; fi
  sleep 120
done
log "评测A落盘: $n 行 — 计算 permuted 全量分析"

$PYTHON analyze_t3ret_full.py --results $PERM_OUT \
    --label "A4去偏实验 permuted 全量(训练同分布口径)" \
    > $LOG_DIR/analysis_a4deb_permuted.log 2>&1 || log "WARN permuted 分析失败(见 analysis_a4deb_permuted.log)"

log "===== PERMUTED ANALYSIS DONE（不启动 orig600） ====="
