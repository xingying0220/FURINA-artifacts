#!/bin/bash
# 简化版 watcher：等 200 eval 完成 -> 校验 -> 启动 1858 全量
set -u
BASE=/root/autodl-tmp
PYTHON=$BASE/envs/soup/bin/python
LOG=$BASE/logs/watch_200_to_full.log
OUT_200=$BASE/student_t1_a3fix_val_results_200.jsonl
OUT_FULL=$BASE/student_t1_a3fix_val_results.jsonl
LOG_200=$BASE/logs/eval_t1_a3fix_200_v2.log
LOG_FULL=$BASE/logs/eval_t1_a3fix_full.log

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }

# 单实例锁
exec 9>/tmp/watch_200_v2.lock
flock -n 9 || { echo "lock held, exit"; exit 3; }

log "watcher v2 started"

# 等待 eval 进程出现再消失
while true; do
    n=$(pgrep -c -f "eval_student_pipeline.py.*t1a3fix" 2>/dev/null || echo 0)
    if [ "$n" -gt 0 ]; then
        break
    fi
    sleep 5
done
log "eval process detected, waiting for completion"

# 等待 eval 进程结束
while true; do
    n=$(pgrep -c -f "eval_student_pipeline.py.*t1a3fix" 2>/dev/null || echo 0)
    if [ "$n" -eq 0 ]; then
        break
    fi
    sleep 20
done
log "eval process finished"
sleep 5

# 校验结果
if ! grep -q "RESULT" "$LOG_200"; then
    log "ABNORMAL: no RESULT marker. NOT starting full."
    exit 1
fi

STATS=$($PYTHON - "$OUT_200" << 'PY'
import json, sys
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
verdict = "GOOD" if (ok>=150 and a3rate>=75) else "BAD"
print(f"{verdict} {total} {ok} {err} {a3rate:.1f} {vacc:.2f}")
PY
)
set -- $STATS
VERDICT=$1; TOTAL=$2; N_OK=$3; N_ERR=$4; A3_RATE=$5; VALID_ACC=$6
log "200 result: total=$TOTAL ok=$N_OK err=$N_ERR A3_parse=${A3_RATE}% valid_acc=${VALID_ACC}%"

if [ "$VERDICT" != "GOOD" ]; then
    log "ABNORMAL. Full eval NOT started."
    exit 1
fi

# 复制 ok 记录到全量文件
if [ ! -f "$OUT_FULL" ]; then
    $PYTHON - "$OUT_200" "$OUT_FULL" << 'PY'
import json, sys
with open(sys.argv[1]) as fi, open(sys.argv[2], "w") as fo:
    for line in fi:
        r=json.loads(line)
        if r.get("status")=="ok":
            fo.write(line)
PY
    log "copied $(wc -l < $OUT_FULL) ok records"
fi

# 启动全量
cd $BASE/scripts
nohup $PYTHON eval_student_pipeline.py --tag t1a3fix --seed 42 --n 1858 --gpu_mem 0.93 \
    --out "$OUT_FULL" > "$LOG_FULL" 2>&1 &
log "full 1858 eval started, PID=$!"
