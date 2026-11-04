#!/bin/bash
# chain2: A2_v2 训练完成 -> combo 软链接 -> combo dev 评测(SC5+硬路由, 带阶段缓存) -> DONE
BASE=/root/autodl-tmp
ADAPTER_BASE=$BASE/adapters
SEED=42
LOG=$BASE/chain_combo_a5.log
CACHE=$BASE/stage_cache
echo "[chain2] started at $(date)" > $LOG

while true; do
  if [ -f $BASE/train_A2_v2.log ] && ! ps aux | grep train_qlora | grep -v grep | grep -q A2_v2; then
    if [ -f $ADAPTER_BASE/A2_A2_v2_seed${SEED}/final/adapter_model.safetensors ]; then
      echo "[chain2] A2_v2 done at $(date)" >> $LOG
      break
    fi
  fi
  sleep 120
done

# combo 软链接: A1/A3=t3ret, A2=A2_v2, A4=A4_v2
declare -A SRC=( [A1]=A1_t3ret_seed${SEED} [A2]=A2_A2_v2_seed${SEED} \
                 [A3]=A3_t3ret_seed${SEED} [A4]=A4_A4_v2_seed${SEED} )
for A in A1 A2 A3 A4; do
  LINK=$ADAPTER_BASE/${A}_combo_seed${SEED}
  [ -e "$LINK" ] || ln -s "$ADAPTER_BASE/${SRC[$A]}" "$LINK"
  echo "[chain2] symlink $LINK -> ${SRC[$A]}" >> $LOG
done

echo "[chain2] starting combo eval (SC5) at $(date)" >> $LOG
cd $BASE
$BASE/envs/soup/bin/python scripts/eval_student_pipeline.py \
  --tag combo --use_retrieval --a4_sc 5 --route_t 0.3 \
  --cache_dir $CACHE \
  --out $BASE/student_combo_dev_results.jsonl > $BASE/eval_combo_dev.log 2>&1
echo "[chain2] combo eval done at $(date)" >> $LOG
grep -iE 'RESULT|top1_acc' $BASE/eval_combo_dev.log | tail -3 >> $LOG
echo "DONE" >> $LOG
