# -*- coding: utf-8 -*-
"""τ=0.45 主值全套论文数字：acc/Wilson + guard 统计 + 分段 + McNemar"""
import json
import math
import pandas as pd
from math import comb

PARQUETS = ["/root/autodl-tmp/data/2024.parquet",
            "/root/autodl-tmp/data/2025.parquet",
            "/root/autodl-tmp/data/2026.parquet"]
RESULTS = "/root/autodl-tmp/student_t3ret_retrieval_val_results.jsonl"
PAYLOADS = "/root/autodl-tmp/val_payloads.jsonl"
TAU = 0.45

score = {}
for pq in PARQUETS:
    df = pd.read_parquet(pq, columns=["Id", "Score"])
    for i, s in zip(df["Id"], df["Score"]):
        score[int(i)] = int(s)

def vote_top(cand_map):
    return sorted(cand_map.items(), key=lambda kv: (-score.get(int(kv[1]), 0), kv[0]))[0][0]

def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z*z/n
    c = (p + z*z/(2*n)) / d
    h = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / d
    return (c - h, c + h)

def mcnemar_exact(b, c):
    if b + c == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(b + c, i) for i in range(k + 1)) / 2 ** (b + c))

payloads = {int(json.loads(l)["QuestionId"]): json.loads(l)
            for l in open(PAYLOADS, encoding="utf-8")}

stats = {}
b_gv01 = b_gv10 = b_gs01 = b_gs10 = b_sv01 = b_sv10 = 0
guard_cnt = flip_c = flip_b = 0
for line in open(RESULTS, encoding="utf-8"):
    r = json.loads(line)
    if r.get("status") != "ok":
        continue
    qid = int(r["QuestionId"])
    p = payloads.get(qid)
    if not p:
        continue
    vt = vote_top(p["cand_map"])
    rank = sorted(r["a4_ranking"], key=lambda x: -x.get("p_best", 0.0))
    p1 = rank[0].get("p_best", 0.0)
    p2 = rank[1].get("p_best", 0.0) if len(rank) > 1 else 0.0
    top1, gold = r["student_top_letter"], r["gold_letter"]
    guarded = top1 != vt and (p1 - p2) < TAU
    sel = vt if guarded else top1
    g, v, s = (sel == gold), (vt == gold), (top1 == gold)
    if v and not g: b_gv01 += 1
    if g and not v: b_gv10 += 1
    if g and not s: b_gs10 += 1
    if s and not g: b_gs01 += 1
    if s and not v: b_sv10 += 1
    if v and not s: b_sv01 += 1
    if guarded:
        guard_cnt += 1
        if g and not s: flip_c += 1
        if s and not g: flip_b += 1
    sv = score.get(int(p["cand_map"].get(vt, -1)), 0)
    nc = len(p["cand_map"])
    seg = ("single" if nc == 1 else
           "zero_gold" if sv == 0 and p.get("accepted") else
           "zero_nogold" if sv == 0 else
           "top" if sv > 0 else "tied")
    d = stats.setdefault(seg, dict(n=0, stu=0, vot=0, grd=0))
    d["n"] += 1; d["stu"] += s; d["vot"] += v; d["grd"] += g

N = sum(d["n"] for d in stats.values())
KS = sum(d["stu"] for d in stats.values())
KV = sum(d["vot"] for d in stats.values())
KG = sum(d["grd"] for d in stats.values())
print(f"TAU={TAU}  N={N}")
print(f"student : {KS}  acc={KS/N:.4f}  Wilson[{wilson(KS,N)[0]:.4f},{wilson(KS,N)[1]:.4f}]")
print(f"votes   : {KV}  acc={KV/N:.4f}  Wilson[{wilson(KV,N)[0]:.4f},{wilson(KV,N)[1]:.4f}]")
print(f"guarded : {KG}  acc={KG/N:.4f}  Wilson[{wilson(KG,N)[0]:.4f},{wilson(KG,N)[1]:.4f}]")
print(f"guard_cnt={guard_cnt} ({guard_cnt/N:.1%})  改对={flip_c} 改错={flip_b} 净={flip_c-flip_b}")
print()
print(f"{'seg':<12}{'n':>5}  {'student':>8}  {'votes':>8}  {'guarded':>8}")
for s in ("zero_gold", "zero_nogold", "tied", "top", "single"):
    if s not in stats:
        continue
    d = stats[s]
    print(f"{s:<12}{d['n']:>5}  {d['stu']/d['n']:>8.4f}  {d['vot']/d['n']:>8.4f}  {d['grd']/d['n']:>8.4f}")
print()
print(f"guarded vs votes : +{b_gv10}/-{b_gv01}  McNemar p={mcnemar_exact(b_gv10,b_gv01):.4f}")
print(f"guarded vs student: +{b_gs10}/-{b_gs01}  McNemar p={mcnemar_exact(b_gs10,b_gs01):.4f}")
print(f"student vs votes : +{b_sv10}/-{b_sv01}  McNemar p={mcnemar_exact(b_sv10,b_sv01):.4f}")
