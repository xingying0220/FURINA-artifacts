#!/bin/bash
# ============================================================
# 过滤版（rejection sampling）student 全链：SFT -> patch -> 等 a4only -> 训练 -> val 评测
# 背景：上线 combo（A1/A3=t3ret, A2=A2_v2_3ep, A4=A4_v2）全部训于未过滤数据；
#       过滤（9421/5333, gold_agreement）只算过从未训练。本链补上该对照，
#       与 combo 唯一差异 = 轨迹过滤（prompt 同为 v2 最终版，seed/maxlen 相同）。
# A1 两版共用（不接触仲裁对错，与 retrain_chain_correct.sh 论证一致）。
# 标记：DONE_FILTERED_ALL / FATAL_*；日志 logs/chain_filtered.log
# ============================================================
set -u
BASE=/root/autodl-tmp
PY=$BASE/envs/soup/bin/python
SCRIPTS=$BASE/scripts
LOG_DIR=$BASE/logs
LOG=$LOG_DIR/chain_filtered.log
SD=$BASE/sft_data_t3ret_correct
TAG=t3retc
cd $SCRIPTS
log(){ echo "$(date '+%m-%d %H:%M:%S') $*" | tee -a $LOG; }
die(){ log "FATAL: $*"; echo "FATAL_$2" >> $LOG; exit 1; }

log "===== filtered chain start ====="

# ---- 1. 过滤版 SFT（纯 CPU，可与 a4only eval 并行）----
if [ ! -s $SD/A4_train.jsonl ]; then
  log "[1] SFT gen from teacher_trajectories_t3ret_correct.jsonl ..."
  $PY -u prepare_sft_data_t3.py --traj $BASE/teacher_trajectories_t3ret_correct.jsonl \
      --use_retrieval --a4_route_target --out_dir $SD \
      > $LOG_DIR/prepare_sft_t3retc.log 2>&1 || die "SFT gen" SFT
else
  log "[1] $SD exists, skip gen"
fi
for a in A1 A2 A3 A4; do
  n=$(wc -l < $SD/${a}_train.jsonl 2>/dev/null || echo 0)
  log "  $a train=$n val=$(wc -l < $SD/${a}_val.jsonl 2>/dev/null || echo 0)"
  [ "$n" -ge 8000 ] || die "$a train too small ($n)" SFT_COUNT
done

# ---- 2. patch A4 system -> SYS_A4_VOTES（幂等，与 v2 链一致）----
log "[2] patch A4 system"
$PY - <<'EOF' >> $LOG 2>&1
import json, sys
sys.path.insert(0, "/root/autodl-tmp/scripts")
from prepare_sft_data_t3 import SYS_A4_VOTES
for fn in ["/root/autodl-tmp/sft_data_t3ret_correct/A4_train.jsonl",
           "/root/autodl-tmp/sft_data_t3ret_correct/A4_val.jsonl"]:
    rows = [json.loads(l) for l in open(fn)]
    for r in rows:
        assert r["messages"][0]["role"] == "system"
        r["messages"][0]["content"] = SYS_A4_VOTES
    with open(fn, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(fn, len(rows), "patched")
s = json.loads(open("/root/autodl-tmp/sft_data_t3ret_correct/A4_train.jsonl").readline())["messages"][0]["content"]
for m in ["ARITY EFFECT", "INTENT MODIFIER", "ZERO-VOTE", "VOTE STRATEGY"]:
    assert m in s, "MISSING " + m
print("A4 system markers OK")
EOF
[ $? -eq 0 ] || die "patch" PATCH

# ---- 3. 等 a4only 释放 GPU ----
log "[3] waiting DONE_CV_A4ONLY ..."
while ! grep -qE 'DONE_CV_A4ONLY|FATAL_CV_A4ONLY' $BASE/chain_cv_a4only.log 2>/dev/null; do sleep 60; done
grep -q DONE_CV_A4ONLY $BASE/chain_cv_a4only.log || die "a4only failed" WAIT
log "[3] a4only done, GPU free"

# ---- 4. A1 复用 t3ret（两版共用）----
ln -sfn $BASE/adapters/A1_t3ret_seed42 $BASE/adapters/A1_${TAG}_seed42
log "[4] A1_${TAG}_seed42 -> A1_t3ret_seed42"

# ---- 5. 训练 A2(2ep, 对齐 A2_v2) / A3(3ep) / A4(3ep, 对齐 A4_v2) ----
for spec in "A2 2" "A3 3" "A4 3"; do
  set -- $spec; a=$1; ep=$2
  if [ -s $BASE/adapters/${a}_${TAG}_seed42/final/adapter_model.safetensors ]; then
    log "[5] $a already trained, skip"; continue
  fi
  log "[5] train $a epochs=$ep ..."
  $PY -u train_qlora.py --agent $a --data_dir $SD --tag $TAG --seed 42 \
      --epochs $ep --max_length 2048 > $LOG_DIR/train_${a}_${TAG}.log 2>&1 \
      || die "train $a" TRAIN_$a
  log "  $a done"
done

# ---- 6. val 全链评测 ----
log "[6] eval val --tag $TAG"
D=$BASE/stage_cache_t3retc; mkdir -p $D
$PY -u eval_student_pipeline.py --tag $TAG --use_retrieval --route_t 0.3 \
    --cache_dir $D --out $BASE/student_t3retc_val_results.jsonl \
    > $LOG_DIR/eval_t3retc_val.log 2>&1 || die "eval" EVAL
grep -iE 'top1_acc' $LOG_DIR/eval_t3retc_val.log | tail -1 | tee -a $LOG

log "===== filtered chain ALL DONE ====="
echo DONE_FILTERED_ALL >> $LOG
