#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""本地逐字符定位 A3 失败文本的 JSON 错误"""
import json

rows = [json.loads(l) for l in open("diag_a3_raw.jsonl", encoding="utf-8")]
fails = [r for r in rows if not r["strict_parse"]]
print("失败:", len(fails))

from collections import Counter
ctx_types = Counter()
samples = []
for r in fails:
    t = r["text"]
    s = t.find("{")
    frag = t[s:]
    try:
        json.loads(frag)
    except json.JSONDecodeError as e:
        pos = e.pos
        ctx = frag[max(0, pos-45):pos+15]
        bad = frag[pos] if pos < len(frag) else "<EOF>"
        ctx_types[(e.msg, bad)] += 1
        if len(samples) < 12:
            samples.append((r["idx"], e.msg, pos, repr(ctx), bad))

for k, v in ctx_types.most_common():
    print(v, k)
print()
for idx, msg, pos, ctx, bad in samples:
    print(f"#{idx} {msg} pos={pos} bad={bad!r}")
    print("   ", ctx)
