# -*- coding: utf-8 -*-
"""汇报用：汇总 ablation/ 全部结果行真实 acc。"""
import json, glob, os

def acc(p):
    rs = [json.loads(l) for l in open(p, encoding="utf-8")]
    n = len(rs)
    ok = sum(1 for r in rs if r.get("student_top_letter") == r.get("gold_letter"))
    return n, ok / n if n else 0.0

for p in sorted(glob.glob("/root/autodl-tmp/ablation/student_*.jsonl")):
    try:
        n, a = acc(p)
        print(f"{os.path.basename(p):36s} n={n:4d} acc={a:.4f}")
    except Exception as e:
        print(f"{os.path.basename(p):36s} ERR {e}")
