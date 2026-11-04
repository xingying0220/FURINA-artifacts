#!/bin/bash
# A4 完成后自动启动 T1 重评测
# 1. 等待 A4 final adapter 落盘
# 2. 启动 200 题快速评测（~1.5h）
# 3. 200 题完成后自动继续跑完整 1858 题（断点续跑）

A4_FINAL="/root/autodl-tmp/adapters/A4_seed42_a3fix/final/adapter_model.safetensors"
LOG="/root/autodl-tmp/logs/watch_a4_eval.log"
PYTHON="/root/autodl-tmp/envs/soup/bin/python"
EVAL_SCRIPT="/root/autodl-tmp/scripts/eval_student_pipeline.py"
OUT_200="/root/autodl-tmp/student_t1_a3fix_val_results_200.jsonl"
OUT_FULL="/root/autodl-tmp/student_t1_a3fix_val_results.jsonl"

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }

log "watcher started, waiting for A4 final: $A4_FINAL"

while true; do
    if [ -f "$A4_FINAL" ]; then
        log "A4 final detected!"
        # 等 10s 确保文件写完
        sleep 10
        # 再次确认
        if [ -f "$A4_FINAL" ]; then
            break
        fi
    fi
    sleep 30
done

log "A4 training complete. Starting 200-question quick eval..."
cd /root/autodl-tmp/scripts

# 200 题快速评测
$PYTHON $EVAL_SCRIPT --tag t1a3fix --seed 42 --n 200 --gpu_mem 0.93 \
    --out "$OUT_200" > /root/autodl-tmp/logs/eval_t1_a3fix_200.log 2>&1

log "200-question eval done. Checking results..."
if [ -f "$OUT_200" ]; then
    N=$(wc -l < "$OUT_200")
    log "200-question eval: $N results"
    # 输出快速统计
    $PYTHON -c "
import json
ok=err=0
correct=0
a3_ok=a3_fail=0
with open('$OUT_200') as f:
    for line in f:
        r=json.loads(line)
        if r.get('status')=='ok':
            ok+=1
            if r.get('correct'): correct+=1
            # 检查 A3 解析
            t=r.get('trajectory',{})
            if t.get('critiques'): a3_ok+=1
            else: a3_fail+=1
        else:
            err+=1
total=ok+err
print(f'=== 200题快速结果 ===')
print(f'总数: {total}, 成功: {ok}, 失败: {err}')
print(f'有效裁定 acc: {correct}/{ok} = {correct/max(ok,1):.4f}')
print(f'全集 acc: {correct}/{total} = {correct/max(total,1):.4f}')
print(f'A3 解析成功率: {a3_ok}/{ok} = {a3_ok/max(ok,1):.4f}')
print(f'A3 失败: {a3_fail}')
" 2>&1 | tee -a "$LOG"
fi

log "Starting full 1858-question eval (resume from 200)..."
# 复制 200 题结果到完整结果文件，然后断点续跑
if [ -f "$OUT_200" ] && [ ! -f "$OUT_FULL" ]; then
    cp "$OUT_200" "$OUT_FULL"
    log "copied 200 results to full file, will resume from there"
fi

# 完整 1858 题评测（断点续跑，自动跳过已完成的 200 题）
$PYTHON $EVAL_SCRIPT --tag t1a3fix --seed 42 --n 1858 --gpu_mem 0.93 \
    --out "$OUT_FULL" > /root/autodl-tmp/logs/eval_t1_a3fix_full.log 2>&1

log "Full eval done. Final stats:"
$PYTHON -c "
import json
ok=err=0
correct=0
a3_ok=a3_fail=0
with open('$OUT_FULL') as f:
    for line in f:
        r=json.loads(line)
        if r.get('status')=='ok':
            ok+=1
            if r.get('correct'): correct+=1
            t=r.get('trajectory',{})
            if t.get('critiques'): a3_ok+=1
            else: a3_fail+=1
        else:
            err+=1
total=ok+err
print(f'=== 完整 1858 题结果 ===')
print(f'总数: {total}, 成功: {ok}, 失败: {err}')
print(f'有效裁定 acc: {correct}/{ok} = {correct/max(ok,1):.4f}')
print(f'全集 acc: {correct}/{total} = {correct/max(total,1):.4f}')
print(f'A3 解析成功率: {a3_ok}/{ok} = {a3_ok/max(ok,1):.4f}')
print(f'A3 失败: {a3_fail}')
" 2>&1 | tee -a "$LOG"

log "all done"
