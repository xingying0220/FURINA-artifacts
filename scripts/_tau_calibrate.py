# -*- coding: utf-8 -*-
"""tau 的数据驱动估计：
1) 分歧题按 margin 分桶 -> 学生胜率 vs 票数胜率 -> 自然交叉点
2) A半细网格(0.30-0.50,step0.01)搜最优 -> B半验证（含 0.425）
"""
import json
import random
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
    vt = vote_top(p["cand_map"])
    rank = sorted(r["a4_ranking"], key=lambda x: -x.get("p_best", 0.0))
    p1 = rank[0].get("p_best", 0.0)
    p2 = rank[1].get("p_best", 0.0) if len(rank) > 1 else 0.0
    m = p1 - p2
    if r["student_top_letter"] != vt:
        items.append(dict(qid=qid, gold=r["gold_letter"], top1=r["student_top_letter"],
                          m=m, vt=vt))

print(f"分歧题 n={len(items)} / 1857")
print("\n=== 1) margin 分桶：学生 vs 票数 胜率（分歧题内）===")
print("margin桶     n    学生acc   票数acc   更优")
edges = [0, .05, .10, .15, .20, .25, .30, .35, .40, .45, .50, .60, .71]
for lo, hi in zip(edges[:-1], edges[1:]):
    g = [x for x in items if lo <= x["m"] < hi]
    if not g:
        continue
    st = sum(1 for x in g if x["top1"] == x["gold"]) / len(g)
    vo = sum(1 for x in g if x["vt"] == x["gold"]) / len(g)
    win = "学生" if st > vo else ("票数" if vo > st else "平")
    print(f"[{lo:.2f},{hi:.2f})  {len(g):4d}   {st:.4f}   {vo:.4f}   {win}")

# 自然交叉点：累计口径下学生胜率被票数反超的 margin 边界
print("\n=== 累计口径（margin<tau 的分歧题内，学生 vs 票数）===")
print("tau    n    学生acc   票数acc   更优")
for tau in (0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.425, 0.45, 0.50):
    g = [x for x in items if x["m"] < tau]
    st = sum(1 for x in g if x["top1"] == x["gold"]) / len(g)
    vo = sum(1 for x in g if x["vt"] == x["gold"]) / len(g)
    win = "学生" if st > vo else ("票数" if vo > st else "平")
    print(f"{tau:<6} {len(g):4d}  {st:.4f}   {vo:.4f}   {win}")

print("\n=== 2) A半细网格 -> B半验证 ===")
rng = random.Random(123)
allrecs = []
for r in recs:
    qid = int(r["QuestionId"])
    p = payloads.get(qid)
    if not p:
        continue
    vt = vote_top(p["cand_map"])
    rank = sorted(r["a4_ranking"], key=lambda x: -x.get("p_best", 0.0))
    p1 = rank[0].get("p_best", 0.0)
    p2 = rank[1].get("p_best", 0.0) if len(rank) > 1 else 0.0
    allrecs.append(dict(qid=qid, gold=r["gold_letter"], top1=r["student_top_letter"],
                        m=p1 - p2, vt=vt))
rng.shuffle(allrecs)
A, B = allrecs[:len(allrecs)//2], allrecs[len(allrecs)//2:]

def guarded(data, tau):
    return sum(1 for x in data
               if (x["vt"] if (x["top1"] != x["vt"] and x["m"] < tau) else x["top1"]) == x["gold"]) / len(data)

print("tau    A半      B半")
best_t, best_a = None, -1
for i in range(30, 51):
    tau = i / 100
    a = guarded(A, tau)
    b = guarded(B, tau)
    mark = ""
    if a > best_a:
        best_a, best_t = a, tau
    print(f"{tau:.2f}  {a:.4f}  {b:.4f}")
print(f"\nA半最优 tau={best_t} ({best_a:.4f})")
print(f"B半 @tau={best_t}: {guarded(B, best_t):.4f}")
print(f"B半 @tau=0.425: {guarded(B, 0.425):.4f}")
print(f"B半 @tau=0.40:  {guarded(B, 0.4):.4f}")
print(f"B半 学生原版:    {sum(1 for x in B if x['top1']==x['gold'])/len(B):.4f}")
print(f"B半 纯票数:      {sum(1 for x in B if x['vt']==x['gold'])/len(B):.4f}")
