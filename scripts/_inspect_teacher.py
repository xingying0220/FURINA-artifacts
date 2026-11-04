# -*- coding: utf-8 -*-
import json
p = "/root/autodl-tmp/teacher_val_trajectories.jsonl"
n = 0
first = None
for line in open(p, encoding="utf-8"):
    n += 1
    if first is None:
        first = json.loads(line)
print("lines:", n)
print("keys:", list(first.keys()))
def peek(o, depth=0):
    if depth > 2:
        return None
    if isinstance(o, dict):
        return {k: peek(v, depth + 1) for k, v in list(o.items())[:8]}
    if isinstance(o, list):
        return [peek(o[0], depth + 1)] if o else []
    s = str(o)
    return s[:60]
print("sample:", json.dumps(peek(first), ensure_ascii=False)[:1500])
