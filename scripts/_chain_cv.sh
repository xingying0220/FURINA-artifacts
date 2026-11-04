#!/bin/bash
# _chain_cv.sh — CV 跨域零样本迁移实验链（待命版）
# 触发条件：chain_rest.log 出现 ^DONE$（A5 训练→a5gen→config2 全部完成）
# 若 chain_rest.log 出现 FATAL 则本链放弃（人工介入后再决定）
# 题集：/root/autodl-tmp/cv_payloads.jsonl（1800 题，内嵌 votes，无检索案例）
# 缓存纪律：full 跑在 stage_cache_cv（tag=cv）；下游配置各自独立 cache_dir，
#   只复制“输入与 full 完全一致”的上游阶段缓存（防覆写污染教训）：
#   - woA3 / a3route      : A1/A2/A3 输入同 full → 复制三个，--start_stage A4
#   - woA2 / woA2+a3route : A3 输入含 A2 报告会变 → 只复制 A1，--start_stage A3
#   - woA1                : A2/A3 输入都变 → 不复制，--start_stage A2
#   - woA4                : 无 A4 → --start_stage A4 --drop A4（秒级）
# 每格跑完校验行数==1800，否则 FATAL 中止。
set -u
cd /root/autodl-tmp
PY=/root/autodl-tmp/envs/soup/bin/python
LOG=/root/autodl-tmp/chain_cv.log
REST=/root/autodl-tmp/chain_rest.log
PAY=/root/autodl-tmp/cv_payloads.jsonl
N=1800
CV=stage_cache_cv

echo "[cv] watcher started at $(date)" >> $LOG
# 等待主链 DONE；若主链 FATAL 则退出
while true; do
  if grep -q '^DONE$' $REST 2>/dev/null; then break; fi
  if grep -q 'FATAL' $REST 2>/dev/null; then
    echo "[cv] FATAL: upstream chain_rest failed, abort at $(date)" >> $LOG; exit 1
  fi
  sleep 60
done
echo "[cv] upstream DONE detected at $(date)" >> $LOG

run_cfg () {  # $1=名称 $2=out $3=cache_dir $4=eval 额外参数
  local name=$1 out=$2 cdir=$3 extra=$4
  echo "[cv] $name start at $(date)" >> $LOG
  $PY scripts/eval_student_pipeline.py --tag cv --route_t 0.3 \
      --payloads $PAY --n $N --cache_dir $cdir \
      --out ablation/$out $extra >> ablation/eval_cv_$name.log 2>&1
  local rc=$?
  if [ $rc -ne 0 ]; then
    echo "[cv] FATAL: $name eval rc=$rc at $(date)" >> $LOG; exit 1
  fi
  local cnt
  cnt=$(wc -l < ablation/$out || true)
  if [ "$cnt" != "$N" ]; then
    echo "[cv] FATAL: $name n=$cnt != $N at $(date)" >> $LOG; exit 1
  fi
  echo "[cv] $name done n=$cnt at $(date)" >> $LOG
}

# ---- 1) full（go/no-go 判断格，4 阶段全跑 ~8h）----
mkdir -p $CV
run_cfg full student_cv_full.jsonl $CV ""

# ---- 2) a3route（复制 A1/A2/A3，仅重跑 A4）----
D=stage_cache_cv_a3route; mkdir -p $D
cp $CV/cv_A1.jsonl $CV/cv_A2.jsonl $CV/cv_A3.jsonl $D/
run_cfg a3route student_cv_a3route.jsonl $D "--start_stage A4 --a3_route votes"

# ---- 3) woA3（复制 A1/A2/A3，仅重跑 A4）----
D=stage_cache_cv_woa3; mkdir -p $D
cp $CV/cv_A1.jsonl $CV/cv_A2.jsonl $CV/cv_A3.jsonl $D/
run_cfg woA3 student_cv_woA3.jsonl $D "--start_stage A4 --drop A3"

# ---- 4) woA2+a3route（只复制 A1，A3/A4 重跑）----
D=stage_cache_cv_woa2r; mkdir -p $D
cp $CV/cv_A1.jsonl $D/
run_cfg woA2_a3route student_cv_woA2_a3route.jsonl $D "--start_stage A3 --drop A2 --a3_route votes"

# ---- 5) woA2（只复制 A1，A3/A4 重跑）----
D=stage_cache_cv_woa2; mkdir -p $D
cp $CV/cv_A1.jsonl $D/
run_cfg woA2 student_cv_woA2.jsonl $D "--start_stage A3 --drop A2"

# ---- 6) woA1（全新，A2/A3/A4 重跑）----
D=stage_cache_cv_woa1; mkdir -p $D
run_cfg woA1 student_cv_woA1.jsonl $D "--start_stage A2 --drop A1"

# ---- 7) woA4（无 A4，秒级）----
D=stage_cache_cv_woa4; mkdir -p $D
run_cfg woA4 student_cv_woA4.jsonl $D "--start_stage A4 --drop A4"

# ---- 票数基线（离线，不占 GPU）----
$PY - <<'EOF' >> $LOG 2>&1
import json
ok = tot = 0
for line in open('/root/autodl-tmp/cv_payloads.jsonl', encoding='utf-8'):
    r = json.loads(line)
    v = r['votes']; mx = max(v.values())
    tops = [c for c, x in v.items() if x == mx]
    pick = tops[0]  # 并列取字母序第一，与 SO 票数基线口径一致
    tot += 1; ok += (pick == r['gold_letter'])
print(f'[cv] votes baseline: {ok}/{tot} = {ok/tot:.4f}')
EOF

echo "DONE" >> $LOG
echo "[cv] all configs finished at $(date)" >> $LOG
