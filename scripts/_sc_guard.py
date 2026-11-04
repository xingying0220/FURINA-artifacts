# -*- coding: utf-8 -*-
"""SC=5 置信 guard: 先看 sc_top1_count 结构, 再扫 k"""
import json

SC5 = "/root/autodl-tmp/student_combo_dev_results.jsonl"

rows = []
for line in open(SC5, encoding="utf-8"):
    r = json.loads(line)
    if r.get("status") == "ok":
        rows.append(r)

print("sample sc_top1_count:", json.dumps(rows[0].get("sc_top1_count")), type(rows[0].get("sc_top1_count")))


def sc_conf(r):
    """返回 SC top1 得票比例 0-1; 兼容 int/dict 结构"""
    c = r.get("sc_top1_count")
    if c is None:
        return 1.0
    if isinstance(c, (int, float)):
        return c / 5.0
    if isinstance(c, dict):
        # 形如 {letter: count} 或 {"count": n, "total": 5}
        if "count" in c:
            return c["count"] / max(c.get("total", 5), 1)
        return max(c.values()) / 5.0
    return 1.0


def acc(rows, pick):
    return sum(1 for r in rows if pick(r) == r["gold_letter"]) / len(rows)


print(f"n={len(rows)} baseline={acc(rows, lambda r: r['student_top_letter']):.4f}")
print("--- sc_conf guard: conf < k 且学生!=票数 -> 改信票数 ---")
for k in [0.2, 0.4, 0.6, 0.8, 1.0]:
    def p(r, k=k):
        top1, vt = r["student_top_letter"], r["vote_top_letter"]
        if top1 == vt:
            return top1
        return vt if sc_conf(r) < k else top1
    print(f"k={k}: {acc(rows, p):.4f}")

# 分布
from collections import Counter
dist = Counter(round(sc_conf(r), 2) for r in rows if r["student_top_letter"] != r["vote_top_letter"])
print("disagree 题 sc_conf 分布:", sorted(dist.items()))
