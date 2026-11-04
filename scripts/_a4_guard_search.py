# -*- coding: utf-8 -*-
"""A4 退守机制后处理网格搜索（在已有 t3ret 结果上，零 GPU）

退守规则：当学生 top1 != 票数最高候选 vote_top 时，
  R1(margin):  若 p_best[top1]-p_best[second] < tau -> 改选 vote_top
  R2(disputed): disputed=true 且 top1 != vote_top -> 改选 vote_top
评估：全量/零票/同票并列/唯一最高票 分段 acc，vs 票数基线与学生原版。
"""
import json
import pandas as pd
from collections import defaultdict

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
    """票数最高候选字母；并列取字母序第一个（与票数基线口径一致）"""
    scored = sorted(cand_map.items(), key=lambda kv: (-score.get(int(kv[1]), 0), kv[0]))
    return scored[0][0]

payloads = {int(json.loads(l)["QuestionId"]): json.loads(l)
            for l in open(PAYLOADS, encoding="utf-8")}

recs = [json.loads(l) for l in open(RESULTS, encoding="utf-8")
        if json.loads(l).get("status") == "ok"]
print(f"ok={len(recs)}")

items = []  # (qid, gold, top1, p1, p2, disputed, vote_top, cand_letters)
for r in recs:
    qid = int(r["QuestionId"])
    p = payloads.get(qid)
    if not p:
        continue
    cmap = p["cand_map"]
    vt = vote_top(cmap)
    votes = {L: score.get(int(a), 0) for L, a in cmap.items()}
    rank = sorted(r["a4_ranking"], key=lambda x: -x.get("p_best", 0.0))
    p1 = rank[0].get("p_best", 0.0)
    p2 = rank[1].get("p_best", 0.0) if len(rank) > 1 else 0.0
    maxv = max(votes.values())
    if all(v <= 0 for v in votes.values()):
        seg = "zero"
    elif sum(1 for v in votes.values() if v == maxv) > 1:
        seg = "tied"
    else:
        seg = "uniquetop"
    items.append(dict(qid=qid, gold=r["gold_letter"], top1=r["student_top_letter"],
                      p1=p1, p2=p2, disp=r["disputed"], vt=vt, seg=seg))

n = len(items)
stu_acc = sum(1 for x in items if x["top1"] == x["gold"]) / n
vote_acc = sum(1 for x in items if x["vt"] == x["gold"]) / n
oracle = sum(1 for x in items
             if x["top1"] == x["gold"] or (x["top1"] != x["vt"] and x["vt"] == x["gold"])) / n
print(f"n={n}")
print(f"student acc = {stu_acc:.4f}")
print(f"vote    acc = {vote_acc:.4f}")
print(f"oracle guard= {oracle:.4f}   (上限：学生错但票对且分独时全换票数)")

def segacc(sel):
    out = {}
    for s in ("zero", "tied", "uniquetop"):
        g = [x for x in items if x["seg"] == s]
        c = sum(1 for x in g if sel(x) == x["gold"])
        out[s] = (c, len(g), c / len(g) if g else 0.0)
    return out

def report(name, sel):
    c = sum(1 for x in items if sel(x) == x["gold"])
    sa = segacc(sel)
    print(f"\n[{name}] overall={c/n:.4f}")
    for s, v in sa.items():
        print(f"   {s:9s} {v[0]:4d}/{v[1]:4d} = {v[2]:.4f}")

print("\n=== 基线 ===")
report("student 原版", lambda x: x["top1"])
report("vote 纯票数", lambda x: x["vt"])

print("\n=== R1: margin<tau 且 top1!=vote_top -> 退守票数 ===")
print("tau    overall  zero    tied    uniquetop  guard_n")
for tau in (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 1.01):
    def sel(x, tau=tau):
        if x["top1"] != x["vt"] and (x["p1"] - x["p2"]) < tau:
            return x["vt"]
        return x["top1"]
    c = sum(1 for x in items if sel(x) == x["gold"])
    sa = segacc(sel)
    gn = sum(1 for x in items if x["top1"] != x["vt"] and (x["p1"] - x["p2"]) < tau)
    print(f"{tau:<6} {c/n:.4f}  {sa['zero'][2]:.4f}  {sa['tied'][2]:.4f}  {sa['uniquetop'][2]:.4f}    {gn}")

print("\n=== R2: disputed 且 top1!=vote_top -> 退守票数 ===")
def sel2(x):
    if x["top1"] != x["vt"] and x["disp"]:
        return x["vt"]
    return x["top1"]
report("R2 disputed退守", sel2)
gn2 = sum(1 for x in items if x["top1"] != x["vt"] and x["disp"])
print(f"guard_n={gn2}")

print("\n=== R3: R1+R2 联合（disputed 或 margin<tau）===")
print("tau    overall  zero    tied    uniquetop  guard_n")
for tau in (0.10, 0.15, 0.20, 0.25, 0.30):
    def sel3(x, tau=tau):
        if x["top1"] != x["vt"] and (x["disp"] or (x["p1"] - x["p2"]) < tau):
            return x["vt"]
        return x["top1"]
    c = sum(1 for x in items if sel3(x) == x["gold"])
    sa = segacc(sel3)
    gn = sum(1 for x in items if x["top1"] != x["vt"] and (x["disp"] or (x["p1"] - x["p2"]) < tau))
    print(f"{tau:<6} {c/n:.4f}  {sa['zero'][2]:.4f}  {sa['tied'][2]:.4f}  {sa['uniquetop'][2]:.4f}    {gn}")
