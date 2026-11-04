# -*- coding: utf-8 -*-
"""检查 A4 输出的 p_best 取值分布: 是否被提示词的硬编码数值(0.7/0.75/0.6)绑架"""
import json
from collections import Counter

PATH = "/root/autodl-tmp/ablation/student_full_single.jsonl"
rows = []
for line in open(PATH, encoding="utf-8"):
    r = json.loads(line)
    if r.get("status") == "ok" and r.get("a4_ranking"):
        rows.append(r)

cnt = Counter()
for r in rows:
    top = max(r["a4_ranking"], key=lambda x: float(x.get("p_best", 0)))
    cnt[round(float(top.get("p_best", 0)), 2)] += 1

n = len(rows)
print(f"n={n}  top1 p_best 取值频率 (top15):")
for v, c in cnt.most_common(15):
    print(f"  p_best={v:.2f}  n={c}  ({c/n:.1%})")

# 硬编码值命中率
hard = {0.60, 0.70, 0.75}
hit = sum(c for v, c in cnt.items() if v in hard)
print(f"\n落在硬编码值 {{0.60,0.70,0.75}} 的比例: {hit}/{n} = {hit/n:.1%}")
