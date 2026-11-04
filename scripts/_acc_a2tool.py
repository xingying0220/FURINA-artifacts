# -*- coding: utf-8 -*-
"""a2tool 实验链收尾：两行 acc + 与关键对照的 delta。"""
import json, os
BASE = "/root/autodl-tmp"

def acc(p):
    rs = [json.loads(l) for l in open(p)]
    n = len(rs)
    ok = sum(1 for r in rs if r.get("student_top_letter") == r.get("gold_letter"))
    return n, ok / n

refs = {
    "full_single": f"{BASE}/ablation/student_full_single.jsonl",
    "woA2": f"{BASE}/ablation/student_woA2.jsonl",
    "a2guard": f"{BASE}/ablation/student_a2guard.jsonl",
}
for name in ["student_a2tool", "student_a2tool_gate"]:
    p = f"{BASE}/ablation/{name}.jsonl"
    if not os.path.exists(p):
        print(f"[a2tool] {name}: MISSING")
        continue
    n, a = acc(p)
    line = f"[a2tool] {name}: n={n} acc={a:.4f}"
    for rn, rp in refs.items():
        if os.path.exists(rp):
            _, ra = acc(rp)
            line += f" | vs {rn} {ra:.4f}: {a - ra:+.4f}"
    print(line)
