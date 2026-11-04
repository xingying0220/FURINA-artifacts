#!/usr/bin/env python3
"""将最新 SYS_A4_VOTES 写入 SFT 数据的 system 字段（幂等）"""
import json, sys
sys.path.insert(0, "/root/autodl-tmp/scripts")
from prepare_sft_data_t3 import SYS_A4_VOTES

NEW = SYS_A4_VOTES
for fname in ["/root/autodl-tmp/sft_data_t3_retrieval_v2/A4_train.jsonl",
              "/root/autodl-tmp/sft_data_t3_retrieval_v2/A4_val.jsonl"]:
    rows = []
    changed = 0
    with open(fname) as f:
        for line in f:
            r = json.loads(line)
            msgs = r["messages"]
            assert msgs[0]["role"] == "system"
            if msgs[0]["content"] != NEW:
                msgs[0]["content"] = NEW
                changed += 1
            rows.append(r)
    with open(fname, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{fname}: {len(rows)} rows, {changed} system fields replaced")

# 校验：首条 system 必须含最新标记
first = json.loads(open("/root/autodl-tmp/sft_data_t3_retrieval_v2/A4_train.jsonl").readline())
s = first["messages"][0]["content"]
for marker in ["ARITY EFFECT", "INTENT MODIFIER", "ZERO-VOTE", "VOTE STRATEGY"]:
    assert marker in s, f"MISSING: {marker}"
print(f"system length: {len(s)} chars, all markers present")
