#!/bin/bash
cd /root/autodl-tmp
PY=/root/autodl-tmp/envs/soup/bin/python
echo '=== retrain_correct_chain.log ==='
cat logs/retrain_correct_chain.log 2>/dev/null | tail -30
echo
echo '=== 10-08 ~ 10-13 修改过的所有日志 ==='
find logs -newermt '2026-10-08' ! -newermt '2026-10-14' -type f | sort | head -25
echo
echo '=== A4_v2 / A2_v2_3ep adapter 内的训练参数 ==='
for a in A4_A4_v2 A2_A2_v2_3ep; do
  echo "-- $a"
  ls adapters/${a}_seed42/ adapters/${a}_seed42/final/ 2>/dev/null | head -12
done
echo
echo '=== v2 SFT 与旧版差异 ==='
$PY - <<'EOF'
import json
for d in ("sft_data_t3_retrieval", "sft_data_t3_retrieval_v2"):
    try:
        line = open(f"/root/autodl-tmp/{d}/A4_train.jsonl", encoding="utf-8").readline()
        r = json.loads(line)
        s = json.dumps(r, ensure_ascii=False)
        print(d, "keys=", list(r.keys()))
        print("  [Vote Counts]:", "[Vote Counts]" in s, " Retrieved case:", "Retrieved case" in s)
    except Exception as e:
        print(d, "ERR", e)
EOF
echo
echo '=== 轨迹文件时间线 ==='
ls -l teacher_trajectories_t3_retrieval.jsonl teacher_trajectories_t3ret_correct.jsonl 2>/dev/null
