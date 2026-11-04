#!/bin/bash
# _chain_final.sh — CV 链 DONE 后自动接力：14B 第二底座四 adapter 训练 → 14B CV 关键 4 格评测
# 触发：chain_cv.log ^DONE$；若 chain_cv.log FATAL 或等待超 48h 则放弃
# 评测口径与 CV 链严格一致：--tag 14b --route_t 0.3 --n 1800，无检索（CV 无案例库）
# 顺带修复 _chain_cv.sh cell-7 隐患：woA4 cache_dir 为空 → cv_A3 落盘后自动补齐 A1/A2/A3
LOG=/root/autodl-tmp/chain_final.log
CVLOG=/root/autodl-tmp/chain_cv.log
BASE=/root/autodl-tmp
PY=/root/autodl-tmp/envs/soup/bin/python
MODEL14B=/root/autodl-tmp/models/Qwen3-14B
N=1800

cd $BASE || exit 1
echo "[final] watcher started at $(date)" >> $LOG

# ---- 1) 等待 CV 链 DONE（轮询期顺手补 woA4 缓存）----
deadline=$(( $(date +%s) + 48*3600 ))
while true; do
  if [ -s stage_cache_cv/cv_A3.jsonl ] && [ ! -s stage_cache_cv_woa4/cv_A3.jsonl ]; then
    mkdir -p stage_cache_cv_woa4
    cp stage_cache_cv/cv_A1.jsonl stage_cache_cv/cv_A2.jsonl stage_cache_cv/cv_A3.jsonl stage_cache_cv_woa4/
    echo "[final] woA4 cache pre-filled at $(date)" >> $LOG
  fi
  # 只检查本次 CV watcher 启动标记之后追加的行，避免历史 FATAL/DONE 误触发
  cvstart=$(grep -n 'watcher started' $CVLOG 2>/dev/null | tail -1 | cut -d: -f1)
  cvstart=${cvstart:-0}
  if [ "$cvstart" -gt 0 ] && tail -n +$cvstart $CVLOG | grep -q '^DONE$'; then break; fi
  if [ "$cvstart" -gt 0 ] && tail -n +$cvstart $CVLOG | grep -q 'FATAL'; then
    echo "[final] FATAL: chain_cv failed, abort at $(date)" >> $LOG; exit 1
  fi
  if [ $(date +%s) -gt $deadline ]; then
    echo "[final] timeout 48h waiting chain_cv DONE, abort at $(date)" >> $LOG; exit 1
  fi
  sleep 300
done
echo "[final] chain_cv DONE detected at $(date)" >> $LOG

# ---- 2) 14B 四 adapter 训练（~20h，3ep 与 combo 配方一致）----
for a in A1 A2 A3 A4; do
  echo "[final] train 14b $a start at $(date)" >> $LOG
  $PY scripts/train_qlora.py --agent $a --tag 14b --base_model $MODEL14B --epochs 3 \
      > train_14b_$a.log 2>&1
  rc=$?
  if [ $rc -ne 0 ]; then
    echo "[final] FATAL: train 14b $a rc=$rc at $(date)" >> $LOG; exit 1
  fi
  if [ ! -s adapters/${a}_14b_seed42/final/adapter_model.safetensors ]; then
    echo "[final] FATAL: 14b $a adapter artifact missing at $(date)" >> $LOG; exit 1
  fi
  echo "[final] train 14b $a done at $(date)" >> $LOG
done

# ---- 3) 14B CV 关键 4 格评测 ----
run14b () {  # $1=名称 $2=out $3=cache_dir $4=额外参数
  local name=$1 out=$2 cdir=$3 extra=$4
  echo "[final] eval 14b $name start at $(date)" >> $LOG
  $PY scripts/eval_student_pipeline.py --tag 14b --route_t 0.3 \
      --payloads $BASE/cv_payloads.jsonl --n $N --cache_dir $cdir \
      --model $MODEL14B --out ablation/$out $extra >> ablation/eval_cv14b_$name.log 2>&1
  local rc=$?
  if [ $rc -ne 0 ]; then
    echo "[final] FATAL: 14b $name eval rc=$rc at $(date)" >> $LOG; exit 1
  fi
  local cnt
  cnt=$(wc -l < ablation/$out || true)
  if [ "$cnt" != "$N" ]; then
    echo "[final] FATAL: 14b $name n=$cnt != $N at $(date)" >> $LOG; exit 1
  fi
  echo "[final] eval 14b $name done n=$cnt at $(date)" >> $LOG
}

# full（全新四阶段）
D=stage_cache_14b; mkdir -p $D
run14b full student_cv14b_full.jsonl $D ""

# woA2+a3route（只复制 A1，A3/A4 重跑）
D=stage_cache_14b_woa2r; mkdir -p $D
cp stage_cache_14b/14b_A1.jsonl $D/
run14b woA2_a3route student_cv14b_woA2_a3route.jsonl $D "--start_stage A3 --drop A2 --a3_route votes"

# woA2（只复制 A1，A3/A4 重跑）
D=stage_cache_14b_woa2; mkdir -p $D
cp stage_cache_14b/14b_A1.jsonl $D/
run14b woA2 student_cv14b_woA2.jsonl $D "--start_stage A3 --drop A2"

# woA4（复制 A1/A2/A3，秒级）
D=stage_cache_14b_woa4; mkdir -p $D
cp stage_cache_14b/14b_A1.jsonl stage_cache_14b/14b_A2.jsonl stage_cache_14b/14b_A3.jsonl $D/
run14b woA4 student_cv14b_woA4.jsonl $D "--start_stage A4 --drop A4"

echo "DONE" >> $LOG
echo "[final] all 14b steps finished at $(date)" >> $LOG
