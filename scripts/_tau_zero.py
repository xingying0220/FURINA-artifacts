# -*- coding: utf-8 -*-
"""zero-vote（全部候选 0 票）段内 guard(τ) 细网格：与 unique-top 同口径单列分析
guard: 学生top1≠票数最高 且 margin<τ -> 选票数, 否则保留学生
"""
import json
from collections import Counter
import pandas as pd

PARQUETS = ["/root/autodl-tmp/data/2024.parquet",
            "/root/autodl-tmp/data/2025.parquet",
            "/root/autodl-tmp/data/2026.parquet"]
RESULTS = "/root/autodl-tmp/student_t3ret_retrieval_val_results.jsonl"
PAYLOADS = "/root/autodl-tmp/val_payloads.jsonl"

score = {}
for pq in PARQUETS:
    dfp = pd.read_parquet(pq, columns=["Id", "Score"])
    for i, s in zip(dfp["Id"], dfp["Score"]):
        score[int(i)] = int(s)

def vote_top(cand_map):
    return sorted(cand_map.items(), key=lambda kv: (-score.get(int(kv[1]), 0), kv[0]))[0][0]

payloads = {int(json.loads(l)["QuestionId"]): json.loads(l)
            for l in open(PAYLOADS, encoding="utf-8")}

rows = []
vt_letters = Counter()
for line in open(RESULTS, encoding="utf-8"):
    r = json.loads(line)
    if r.get("status") != "ok":
        continue
    p = payloads.get(int(r["QuestionId"]))
    if not p:
        continue
    vt = vote_top(p["cand_map"])
    sv = score.get(int(p["cand_map"].get(vt, -1)), 0)
    if sv != 0:
        continue  # 只要零票段
    rank = sorted(r["a4_ranking"], key=lambda x: -x.get("p_best", 0.0))
    p1 = rank[0].get("p_best", 0.0)
    p2 = rank[1].get("p_best", 0.0) if len(rank) > 1 else 0.0
    top1 = r["student_top_letter"]
    vt_letters[vt] += 1
    rows.append(dict(m=p1 - p2, s=top1 == r["gold_letter"], v=vt == r["gold_letter"],
                     agree=top1 == vt))

n = len(rows)
vot = sum(x["v"] for x in rows) / n
stu = sum(x["s"] for x in rows) / n
ndis = sum(not x["agree"] for x in rows)
print(f"zero-vote n={n}  student={stu:.4f}  votes={vot:.4f}  分歧题={ndis}")
print(f"票数基线在零票段的字母分布: {dict(vt_letters)}")

edges = [0.00, 0.10, 0.20, 0.30, 0.40, 0.45, 0.50, 0.60, 0.71]
print("\n分歧题分桶:")
for lo, hi in zip(edges[:-1], edges[1:]):
    g = [x for x in rows if not x["agree"] and lo <= x["m"] < hi]
    if not g:
        continue
    s = sum(x["s"] for x in g) / len(g)
    v = sum(x["v"] for x in g) / len(g)
    net_s = sum(x["s"] for x in g) - sum(x["v"] for x in g)
    print(f"  [{lo:.2f},{hi:.2f}) n={len(g):4d}  student={s:.4f}  votes={v:.4f}  "
          f"diff={s - v:+.4f}  净题数(生-票)={net_s:+d}")

print("\nguarded(τ) on zero-vote:")
res = []
for i in range(0, 72):
    tau = i / 100
    g = sum((x["v"] if (not x["agree"] and x["m"] < tau) else x["s"]) for x in rows) / n
    res.append((tau, g))
for tau, g in res[::10]:
    print(f"  τ={tau:.2f}  guarded={g:.4f}  vs student {g - stu:+.4f}  vs votes {g - vot:+.4f}")
best = max(res, key=lambda t: t[1])
print(f"\nBEST τ={best[0]:.2f}  guarded={best[1]:.4f}  vs student {best[1] - stu:+.4f}  "
      f"vs votes {best[1] - vot:+.4f}")
wins_s = [t for t, g in res if g > stu]
wins_v = [t for t, g in res if g > vot]
print(f"guarded>student 的 τ: {f'{min(wins_s):.2f}~{max(wins_s):.2f}' if wins_s else '无'}")
print(f"guarded>votes    的 τ: {f'{min(wins_v):.2f}~{max(wins_v):.2f}' if wins_v else '无'}")
