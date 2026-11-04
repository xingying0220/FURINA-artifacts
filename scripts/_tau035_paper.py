# -*- coding: utf-8 -*-
"""tau=0.35 主值的完整论文数字：全量 acc + 分段 + Wilson CI + guard 统计"""
import json
import math
import pandas as pd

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
    scored = sorted(cand_map.items(), key=lambda kv: (-score.get(int(kv[1]), 0), kv[0]))
    return scored[0][0]

def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z*z/n
    c = (p + z*z/(2*n)) / d
    h = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / d
    return (c - h, c + h)

payloads = {int(json.loads(l)["QuestionId"]): json.loads(l)
            for l in open(PAYLOADS, encoding="utf-8")}

# 采纳答案 id -> 金标
acc_map = {}
rows = {int(json.loads(l)["QuestionId"]): json.loads(l)
        for l in open(RESULTS, encoding="utf-8")
        if json.loads(l).get("status") == "ok"}
for qid, p in payloads.items():
    acc_map[qid] = p.get("accepted")

def seg(score_val, n_cand, accepted):
    if n_cand == 1:
        return "single"
    if score_val == 0 and accepted:
        return "zero_gold"
    if score_val == 0 and not accepted:
        return "zero_nogold"
    top = max(n_cand - 1, 0)
    return "top" if score_val > 0 else "tied"

# 候选数
ncand = {int(p["QuestionId"]): len(p["cand_map"]) for _, p in ((None, p) for p in payloads.values())}

stats = {}
guard_cnt = 0
flip_c = flip_b = 0
for r in rows.values():
    qid = int(r["QuestionId"])
    p = payloads.get(qid)
    if not p:
        continue
    vt = vote_top(p["cand_map"])
    rank = sorted(r["a4_ranking"], key=lambda x: -x.get("p_best", 0.0))
    p1 = rank[0].get("p_best", 0.0)
    p2 = rank[1].get("p_best", 0.0) if len(rank) > 1 else 0.0
    m = p1 - p2
    top1 = r["student_top_letter"]
    gold = r["gold_letter"]
    guarded = top1 != vt and m < TAU
    sel = vt if guarded else top1
    nc = len(p["cand_map"])
    sv = score.get(int(p["cand_map"].get(vt, -1)), 0)
    s = seg(sv, nc, bool(p.get("accepted")))
    d = stats.setdefault(s, dict(n=0, stu=0, vot=0, grd=0))
    d["n"] += 1
    d["stu"] += (top1 == gold)
    d["vot"] += (vt == gold)
    d["grd"] += (sel == gold)
    if guarded:
        guard_cnt += 1
        if sel == gold and top1 != gold:
            flip_c += 1
        elif sel != gold and top1 == gold:
            flip_b += 1

N = sum(d["n"] for d in stats.values())
KS = sum(d["stu"] for d in stats.values())
KV = sum(d["vot"] for d in stats.values())
KG = sum(d["grd"] for d in stats.values())
print(f"TAU={TAU}  N={N}")
print(f"student : {KS}/{N} = {KS/N:.4f}  Wilson[{wilson(KS,N)[0]:.4f},{wilson(KS,N)[1]:.4f}]")
print(f"votes   : {KV}/{N} = {KV/N:.4f}  Wilson[{wilson(KV,N)[0]:.4f},{wilson(KV,N)[1]:.4f}]")
print(f"guarded : {KG}/{N} = {KG/N:.4f}  Wilson[{wilson(KG,N)[0]:.4f},{wilson(KG,N)[1]:.4f}]")
print(f"guard_cnt={guard_cnt}  改对={flip_c}  改错={flip_b}  净={flip_c-flip_b}")
print()
print(f"{'seg':<11}{'n':>5}  {'student':>8}  {'votes':>8}  {'guarded':>8}")
for s in ("zero_gold", "zero_nogold", "tied", "top", "single"):
    if s not in stats:
        continue
    d = stats[s]
    print(f"{s:<11}{d['n']:>5}  {d['stu']/d['n']:>8.4f}  {d['vot']/d['n']:>8.4f}  {d['grd']/d['n']:>8.4f}")
