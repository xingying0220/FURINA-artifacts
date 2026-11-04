#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""探查 hybrid gate 所需的各数据文件字段结构"""
import json

FILES = {
    "a4_full": "/root/autodl-tmp/a4_votes_full_results.jsonl",
    "traj": "/root/autodl-tmp/teacher_trajectories_t3_retrieval.jsonl",
    "payloads": "/root/autodl-tmp/teacher_payloads.jsonl",
}

for tag, path in FILES.items():
    print(f"\n===== {tag}: {path} =====")
    try:
        with open(path, encoding="utf-8") as f:
            line = f.readline()
        r = json.loads(line)
        def show(obj, prefix="", depth=0):
            if depth > 2:
                return
            if isinstance(obj, dict):
                for k, v in obj.items():
                    if isinstance(v, (dict, list)):
                        print(f"{prefix}{k}: {type(v).__name__} (len={len(v)})")
                        show(v, prefix + "  ", depth + 1)
                    else:
                        s = str(v)
                        print(f"{prefix}{k}: {s[:100]}")
            elif isinstance(obj, list) and obj:
                print(f"{prefix}[0]:")
                show(obj[0], prefix + "  ", depth + 1)
        show(r)
    except FileNotFoundError:
        print("  NOT FOUND")
