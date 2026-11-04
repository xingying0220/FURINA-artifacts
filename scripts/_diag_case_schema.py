#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""查看定性案例所需产物的字段结构（只读）。"""
import json

def peek(path, n=1):
    print(f"\n=== {path} ===")
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= n:
                break
            r = json.loads(line)
            if isinstance(r, dict):
                for k, v in r.items():
                    print(f"  {k}: {type(v).__name__} {str(v)[:110]!r}")
            else:
                print("  ", str(r)[:150])

peek("/root/autodl-tmp/student_combo_test_results.jsonl")
peek("/root/autodl-tmp/test_payloads.jsonl")
peek("/root/autodl-tmp/flagship_baseline.jsonl")
