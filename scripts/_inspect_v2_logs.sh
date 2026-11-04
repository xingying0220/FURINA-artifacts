#!/bin/bash
# 定位 A2_v2_3ep / A4_v2 的训练日志与数据目录
cd /root/autodl-tmp
echo '=== 10-09 ~ 10-13 的 train 日志 ==='
find logs -name 'train_*.log' -newermt '2026-10-08' ! -newermt '2026-10-14' | sort
echo
echo '=== 所有日志中含 v2 tag 的训练头 ==='
for f in $(find logs -name 'train_*.log' | sort); do
  head -1 "$f" | grep -q 'v2' && echo "$f:" && head -1 "$f"
done
echo
echo '=== sft_data_t3_retrieval_v2 与 t3_retrieval 的差异（A4 首行对比）==='
python3 - <<'EOF'
import json
for d in ("sft_data_t3_retrieval", "sft_data_t3_retrieval_v2"):
    try:
        r = json.loads(open(f"/root/autodl-tmp/{d}/A4_train.jsonl", encoding="utf-8").readline())
        u = r.get("user", r.get("messages", [{}])[0].get("content", ""))
        print(d, "keys=", list(r.keys())[:6])
        print("  has [Vote Counts]:", "[Vote Counts]" in str(r))
        print("  has Retrieved case:", "Retrieved case" in str(r))
        print("  user head:", str(u)[:150].replace("\n", " "))
    except Exception as e:
        print(d, "ERR", e)
EOF
echo
echo '=== filter_correct_traj 日志（38.5% 过滤的原始记录）==='
grep -E '保留|丢弃|FILTER_DONE|total' logs/filter_correct_traj.log 2>/dev/null | head -8
ls -l teacher_trajectories_t3ret_correct.jsonl 2>/dev/null
