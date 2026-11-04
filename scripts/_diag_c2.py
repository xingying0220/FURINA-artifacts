#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""核对 C2 是否为"重新生成"，还是"同一草稿 + 报告呈现"（只读）。"""
import json, os
B = "/root/autodl-tmp/a5gen"
r90 = json.loads(open(os.path.join(B, "records.jsonl")).readline())
print("90-set keys:", list(r90.keys()))
for k, v in r90.items():
    if isinstance(v, str) and len(v) > 300:
        print(f"  TEXT {k}: len={len(v)}")
print("\nexpand300 keys:")
r300 = json.loads(open(os.path.join(B, "records_expand300.jsonl")).readline())
print([k for k in r300 if isinstance(r300[k], str) and len(r300[k]) > 200])

# 生成的 C2 若存在：应有一份与 draft 不同的正文
cand = [k for k in r300 if "c2" in k.lower() or "report" in k.lower()]
print("\nexpand300 C2-ish fields:", {k: str(r300[k])[:90] for k in cand})
print("\n90-set C2-ish fields:", {k: str(r90.get(k))[:90] for k in r90 if "c2" in k.lower() or "report" in k.lower()})
