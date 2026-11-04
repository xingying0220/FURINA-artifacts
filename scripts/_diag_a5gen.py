#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""诊断 a5gen 记录结构，寻找 condition/gold/judge 字段（只读）。"""
import json, os

B = "/root/autodl-tmp/a5gen"
recs = [json.loads(l) for l in open(os.path.join(B, "records_expand300.jsonl"), encoding="utf-8") if l.strip()]
print("n_records:", len(recs))
for i, r in enumerate(recs[:1]):
    print("\n-- TOP KEYS --")
    for k, v in r.items():
        s = str(v)
        print(f"  {k}: {type(v).__name__} len={len(s)} {s[:150]!r}")

print("\n-- nested sample --")
r = recs[0]
for k, v in r.items():
    if isinstance(v, dict):
        print(f"  {k}.keys = {list(v.keys())}")
        for kk, vv in list(v.items())[:6]:
            print(f"     {kk}: {str(vv)[:120]!r}")
    elif isinstance(v, list) and v and isinstance(v[0], dict):
        print(f"  {k}: list[{len(v)}] item keys = {list(v[0].keys())}")
        for kk, vv in list(v[0].items())[:6]:
            print(f"     {kk}: {str(vv)[:120]!r}")

print("\n-- gates_expand300 sample --")
g = json.loads(open(os.path.join(B, "gates_expand300.jsonl"), encoding="utf-8").readline())
print(" keys:", list(g.keys()))
for k, v in g.items():
    print(f"   {k}: {str(v)[:130]!r}")
