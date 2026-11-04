# -*- coding: utf-8 -*-
"""guarded(τ=0.35) vs votes 的 McNemar 检验 + 三方两两分歧计数"""
import json
import pandas as pd
from math import comb

PARQUETS = ["/root/autodl-tmp/data/2024.parquet",
            "/root/autodl-tmp/data/2025.parquet",
            "/root/autodl-tmp/data/2026.parquet"]
RESULTS = "/root/autodl-tmp/student_t3ret_retrieval_val_results.jsonl"
PAYLOADS = "/root/autodl-tmp/val_payloads.jsonl"
TAU = 0.35

score = {}
for pq in PARQUETS:
    df = pd.read_parquet(pq, columns=["Id", "Score"])
    for i, s in zip(df["Id"], df["Score"]):
        score[int(i)] = int(s)

def vote_top(cand_map):
    return sorted(cand_map.items(), key=lambda kv: (-score.get(int(kv[1]), 0), kv[0]))[0][0]

payloads = {int(json.loads(l)["QuestionId"]): json.loads(l)
            for l in open(PAYLOADS, encoding="utf-8")}

b01 = b10 = 0  # votes对guarded错 / votes错guarded对 ; guarded对votes错 / guarded错votes对
g_only = s_only = 0  # guarded vs student, student vs votes
s01 = s10 = 0
n = 0
for line in open(RESULTS, encoding="utf-8"):
    r = json.loads(line)
    if r.get("status") != "ok":
        continue
    qid = int(r["QuestionId"])
    p = payloads.get(qid)
    if not p:
        continue
    n += 1
    vt = vote_top(p["cand_map"])
    rank = sorted(r["a4_ranking"], key=lambda x: -x.get("p_best", 0.0))
    p1 = rank[0].get("p_best", 0.0)
    p2 = rank[1].get("p_best", 0.0) if len(rank) > 1 else 0.0
    top1, gold = r["student_top_letter"], r["gold_letter"]
    sel = vt if (top1 != vt and (p1 - p2) < TAU) else top1
    g, v, s = (sel == gold), (vt == gold), (top1 == gold)
    if v and not g: b01 += 1
    if g and not v: b10 += 1
    if g and not s: g_only += 1
    if s and not g: s_only += 1
    if s and not v: s10 += 1
    if v and not s: s01 += 1

def mcnemar_exact(b, c):
    if b + c == 0:
        return 1.0
    k = min(b, c)
    p = sum(comb(b + c, i) for i in range(0, k + 1)) * 2 / 2 ** (b + c)
    return min(1.0, p)

print(f"N={n}")
print(f"guarded vs votes : guarded-only={b10}  votes-only={b01}  McNemar(b={b10},c={b01}) p={mcnemar_exact(b10,b01):.4f}")
print(f"guarded vs student: guarded-only={g_only} student-only={s_only} McNemar p={mcnemar_exact(g_only,s_only):.4f}")
print(f"student vs votes : student-only={s10}  votes-only={s01}  McNemar p={mcnemar_exact(s10,s01):.4f}")
