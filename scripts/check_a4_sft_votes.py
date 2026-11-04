#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""检查 A4 SFT 数据是否为票数先验版"""
import json

p = "/root/autodl-tmp/sft_data_t3_retrieval/A4_train.jsonl"
r = json.loads(open(p).readline())
for m in r["messages"]:
    c = m["content"]
    print(f"[{m['role']}] len={len(c)}")
    if m["role"] == "system":
        print("  mentions votes?", "vote" in c.lower())
        print("  FULL SYSTEM:\n", c)
    if m["role"] == "user":
        print("  has [Vote Counts]?", "[Vote Counts]" in c)
        # 找票数段
        if "[Vote Counts]" in c:
            i = c.find("[Vote Counts]")
            print("  snippet:", c[i:i+120].replace("\n", "\\n"))
    if m["role"] == "assistant":
        print("  label head:", c[:200])
