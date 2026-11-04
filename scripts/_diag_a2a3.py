#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""查看 a2 / a3 的结构，用于把审查意见渲染成自然语言。"""
import json

n = 0
for line in open("/root/autodl-tmp/a5gen/records_expand300.jsonl", encoding="utf-8"):
    r = json.loads(line)
    print("=== Q", r["QuestionId"])
    for k in ("a2", "a3"):
        v = r.get(k)
        print(f"-- {k} type={type(v).__name__}")
        print(json.dumps(v, ensure_ascii=False)[:900])
    n += 1
    if n >= 2:
        break
