#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""检查 T3 vs T1 SFT 标签的 assistant 格式，定位 thinking 泄漏来源"""
import json, glob

paths = {
    "T3_A2": "/root/autodl-tmp/sft_data_t3_retrieval/A2_train.jsonl",
}
# 找 T1 SFT 数据
for p in glob.glob("/root/autodl-tmp/sft_data*/A2_train.jsonl") + glob.glob("/root/autodl-tmp/*/A2_train.jsonl"):
    if "t3_retrieval" not in p:
        paths["T1_A2?"] = p

for name, p in paths.items():
    print(f"\n========== {name}: {p} ==========")
    r = json.loads(open(p).readline())
    for m in r["messages"]:
        c = m["content"]
        head = c[:300].replace("\n", "\\n")
        print(f"  [{m['role']}] len={len(c)}  head: {head}")
    # 统计 assistant 里含多少以 'We need'/'Need' 开头的推理泄漏
    cnt_think, cnt_total = 0, 0
    with open(p) as f:
        for line in f:
            rr = json.loads(line)
            a = [m["content"] for m in rr["messages"] if m["role"] == "assistant"]
            if a:
                cnt_total += 1
                if a[0].lstrip()[:20] in ("We need", "We need ", "Need ") or "We need" in a[0][:60]:
                    cnt_think += 1
    print(f"  assistant labels with thinking-leak: {cnt_think}/{cnt_total}")
