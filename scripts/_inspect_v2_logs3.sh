#!/bin/bash
cd /root/autodl-tmp
PY=/root/autodl-tmp/envs/soup/bin/python
echo '=== A4_A4_v2 README ==='
head -40 adapters/A4_A4_v2_seed42/README.md 2>/dev/null
echo
echo '=== A2_A2_v2_3ep README ==='
head -40 adapters/A2_A2_v2_3ep_seed42/README.md 2>/dev/null
echo
echo '=== trainer_state: steps / epochs / 样本线索 ==='
for a in A4_A4_v2 A2_A2_v2_3ep; do
  echo "-- $a"
  $PY - <<EOF
import json, glob
for p in sorted(glob.glob("adapters/${a}_seed42/checkpoint-*/trainer_state.json"))[-1:]:
    s = json.load(open(p))
    print("  ckpt:", p.split("/")[-2], " global_step:", s.get("global_step"),
          " epoch:", s.get("epoch"), " max_steps:", s.get("max_steps"),
          " num_train_epochs:", s.get("num_train_epochs"),
          " train_batch_size:", s.get("train_batch_size"),
          " grad_accum:", s.get("gradient_accumulation_steps"))
EOF
done
echo
echo '=== 全盘找 sft_data_t3ret_correct 历史 / 其他含 correct 的目录 ==='
find /root/autodl-tmp -maxdepth 2 -name '*correct*' 2>/dev/null
find /root/autodl-tmp -maxdepth 1 -name 'sft*' -type d
echo
echo '=== a4_v2_gate.log（A4_v2 验收记录）==='
head -25 logs/a4_v2_gate.log 2>/dev/null
