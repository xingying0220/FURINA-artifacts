# -*- coding: utf-8 -*-
"""教师管线 val baseline 提取：teacher_val_trajectories.jsonl -> acc"""
import json

PATHS = [
    "/root/autodl-tmp/teacher_val_trajectories.jsonl",
]
for path in PATHS:
    n = ok = 0
    keys = None
    sample = None
    try:
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            if keys is None:
                keys = list(r.keys())
                sample = r
            n += 1
            # 常见字段探测
            ga = r.get("gold_agreement")
            if ga is None:
                meta = r.get("metadata", {}) or {}
                ga = meta.get("gold_agreement")
            if ga is None:
                fin = r.get("final", {}) or r.get("a4", {}) or {}
                ga = fin.get("gold_agreement")
            if ga:
                ok += 1
    except FileNotFoundError:
        print(f"{path}: NOT FOUND")
        continue
    print(f"{path}: n={n}  gold_agreement_acc={ok}/{n}={ok/n:.4f}" if n else f"{path}: n=0")
    if sample:
        print("keys:", keys)
        for k in ("metadata", "final", "a4", "a4_final"):
            if k in sample:
                v = sample[k]
                print(f"  sample[{k}] keys:", list(v.keys()) if isinstance(v, dict) else type(v))
