#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""A5 gates.jsonl 各配置均分（scores 内嵌 dict 版 schema）"""
import json, collections

rows = [json.loads(l) for l in open("/root/autodl-tmp/a4gen/gates.jsonl", encoding="utf-8") if l.strip()]
g = collections.defaultdict(list)
for r in rows:
    for k, v in (r.get("scores") or {}).items():
        g[k].append(float(v))
for k in sorted(g):
    v = g[k]
    print(f"{k:12s} mean={sum(v)/len(v):.3f}  n={len(v)}")
