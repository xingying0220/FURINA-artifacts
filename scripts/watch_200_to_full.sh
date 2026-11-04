#!/bin/bash
# 200 题评测完成 -> 校验 -> 自动接续 1858 全量（断点续跑）
# 安全设计：
#  - 精确匹配 200 eval 进程，避免误判 watcher 自身
#  - 要求日志出现 RESULT 终态标记 + ok 数门槛，防止把 OOM/崩溃当成完成
#  - 只复制 status=ok 的记录（error 若带入全量会被 done_qids 永久跳过）
#  - 异常则不启动全量，写日志退出，等人工判断
set -u
BASE=/root/autodl-tmp
PYTHON=$BASE/envs/soup/bin/python
SCRIPTS=$BASE/scripts
LOG=$BASE/logs/watch_200_to_full.log
OUT_200=$BASE/student_t1_a3fix_val_results_200.jsonl
OUT_FULL=$BASE/student_t1_a3fix_val_results.jsonl
LOG_200=$BASE/logs/eval_t1_a3fix_200.log
LOG_FULL=$BASE/logs/eval_t1_a3fix_full.log
# 技术正常门槛（全量是必跑基线，门槛只用于识别系统崩溃）
MIN_OK=150
MIN_A3_RATE=75   # percent

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }

# 单实例保护（flock，勿删 lockfile）
LOCKFILE=/tmp/watch_200_to_full.lock
exec 9>"$LOCKFILE"
if ! flock -n 9; then echo "another watcher holds lock, exit"; exit 3; fi

log "watcher started; waiting for 200-eval to finish"

# 200 eval 进程（精确按 out 文件路径匹配）
eval200_pid() { pgrep -f "eval_student_pipeline.py.*$(basename "$OUT_200")"; }

while eval200_pid > /dev/null; do sleep 20; done
log "200-eval process exited; verifying it was a real completion..."
sleep 10

# 必须有 RESULT 终态标记
if ! grep -q "==== RESULT" "$LOG_200"; then
    log "ABNORMAL: no RESULT marker in log (possible crash/OOM). Full eval NOT started."
    exit 1
fi
[ -f "$OUT_200" ] || { log "ABNORMAL: out file missing"; exit 1; }

# 统计并校验（结论由 Python 给出，避免 bash 浮点比较/依赖 bc）
STATS=$($PYTHON - "$OUT_200" "$MIN_OK" "$MIN_A3_RATE" << 'PY'
import json, sys
min_ok=int(sys.argv[2]); min_a3=float(sys.argv[3])
ok=err=correct=0; a3ok=0
with open(sys.argv[1]) as f:
    for line in f:
        r=json.loads(line)
        if r.get("status")=="ok":
            ok+=1
            if r.get("correct"): correct+=1
        else:
            err+=1
        if r.get("a3_ok"): a3ok+=1
total=ok+err
a3rate=100*a3ok/total if total else 0
vacc=100*correct/ok if ok else 0
facc=100*correct/total if total else 0
verdict = "GOOD" if (ok>=min_ok and a3rate>=min_a3) else "BAD"
print(f"{verdict} {total} {ok} {err} {a3rate:.1f} {vacc:.2f} {facc:.2f}")
PY
)
set -- $STATS
VERDICT=$1; TOTAL=$2; N_OK=$3; N_ERR=$4; A3_RATE=$5; VALID_ACC=$6; FULL_ACC=$7

log "200 result: total=$TOTAL ok=$N_OK err=$N_ERR A3_parse=${A3_RATE}% valid_acc=${VALID_ACC}% full_acc=${FULL_ACC}%"

if [ "$VERDICT" != "GOOD" ]; then
    log "ABNORMAL: ok<$MIN_OK or A3_parse<${MIN_A3_RATE}%. Full eval NOT started. Waiting for user."
    exit 1
fi

# 只复制 ok 记录到全量文件（若全量已存在则不覆盖，交给断点续跑去重）
if [ -f "$OUT_FULL" ]; then
    log "full out file already exists; will resume from it (not overwriting)"
else
    $PYTHON - "$OUT_200" "$OUT_FULL" << 'PY'
import json, sys
with open(sys.argv[1]) as fi, open(sys.argv[2], "w") as fo:
    for line in fi:
        r=json.loads(line)
        if r.get("status")=="ok":
            fo.write(line)
PY
    n=$(wc -l < "$OUT_FULL")
    log "copied $n ok records -> full file"
fi

# 启动 1858 全量
cd "$SCRIPTS"
nohup $PYTHON eval_student_pipeline.py --tag t1a3fix --seed 42 --n 1858 --gpu_mem 0.93 \
    --out "$OUT_FULL" > "$LOG_FULL" 2>&1 &
log "full 1858 eval started, PID=$!"
sleep 20
grep -E "total=|adapters:" "$LOG_FULL" | head -3 | while read -r l; do log "$l"; done
log "watcher done"
