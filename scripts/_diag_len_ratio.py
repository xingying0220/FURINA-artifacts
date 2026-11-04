#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""核对生成侧草稿与采纳答案的长度比。"""
import json

n = d = t = 0
for line in open("/root/autodl-tmp/a5gen/records_expand300.jsonl", encoding="utf-8"):
    r = json.loads(line)
    d += len(r["draft"].split())
    t += len(r["target"].split())
    n += 1
print("n=", n, "draft_words=", round(d / n), "target_words=", round(t / n),
      "ratio=", round((d / n) / (t / n), 2))
