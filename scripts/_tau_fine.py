# -*- coding: utf-8 -*-
"""tau 细网格：0.32-0.50 步长 0.01，并对比相邻整数级阈值"""
import json
import pandas as pd

PARQUETS = ["/root/autodl-tmp/data/2024.parquet",
            "/root/autodl-tmp/data/2025.parquet",
            "/root/autodl-tmp/data/2026.parquet"]
RESULTS = "/root/autodl-tmp/student_t3ret_retrieval_val_results.jsonl"
PAYLOADS = "/root/autodl-tmp/val_payloads.jsonl"

score = {}
for pq in PARQUETS:
    df = pd.read_parquet(pq, columns=["Id", "Score"])
    for i, s in zip(df["Id"], df["Score"]):
        score[int(i)] = int(s)

def vote_top(cand_map):
    scored = sorted(cand_map.items(), key=lambda kv: (-score.get(int(kv[1]), 0), kv[0]))
    return scored[0][0]

payloads = {int(json.loads(l)["QuestionId"]): json.loads(l)
            for l in open(PAYLOADS, encoding="utf-8")}
recs = [json.loads(l) for l in open(RESULTS, encoding="utf-8")
        if json.loads(l).get("status") == "ok"]

items = []
for r in recs:
    qid = int(r["QuestionId"])
    p = payloads.get(qid)
    if not p:
        continue
    cmap = p["cand_map"]
    vt = vote_top(cmap)
    rank = sorted(r["a4_ranking"], key=lambda x: -x.get("p_best", 0.0))
    p1 = rank[0].get("p_best", 0.0)
    p2 = rank[1].get("p_best", 0.0) if len(rank) > 1 else 0.0
    items.append((qid, r["gold_letter"], r["student_top_letter"], p1, p2, vt))

n = len(items)
stu = sum(1 for x in items if x[2] == x[1]) / n
base = sum(1 for qid, gold, top1, p1, p2, vt in items
           if (vt if (top1 != vt and (p1 - p2) < 0.40) else top1) == gold) / n
print(f"n={n} student={stu:.4f}  tau0.40={base:.4f}")
print("tau    overall  guard_n  delta_vs_0.40")
for i in range(32, 51):
    tau = i / 100
    c = gn = 0
    for qid, gold, top1, p1, p2, vt in items:
        sel = vt if (top1 != vt and (p1 - p2) < tau) else top1
        c += (sel == gold)
        gn += (top1 != vt and (p1 - p2) < tau)
    a = c / n
    print(f"{tau:.2f}  {a:.4f}  {gn:4d}    {a-base:+.4f}")
