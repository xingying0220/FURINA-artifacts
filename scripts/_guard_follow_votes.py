# -*- coding: utf-8 -*-
"""guard(t=0.40) 下最终选择跟随票数的比例: 三类拆分"""
import json
import pandas as pd

PARQUETS = ["/root/autodl-tmp/data/2024.parquet",
            "/root/autodl-tmp/data/2025.parquet",
            "/root/autodl-tmp/data/2026.parquet"]
RESULTS = "/root/autodl-tmp/student_t3ret_retrieval_val_results.jsonl"
PAYLOADS = "/root/autodl-tmp/val_payloads.jsonl"
TAU = 0.40

score = {}
for pq in PARQUETS:
    dfp = pd.read_parquet(pq, columns=["Id", "Score"])
    for i, s in zip(dfp["Id"], dfp["Score"]):
        score[int(i)] = int(s)

def vote_top(cand_map):
    return sorted(cand_map.items(), key=lambda kv: (-score.get(int(kv[1]), 0), kv[0]))[0][0]

payloads = {int(json.loads(l)["QuestionId"]): json.loads(l)
            for l in open(PAYLOADS, encoding="utf-8")}

n = agree = overridden = kept = 0
agr_ok = ovr_ok = kept_ok = 0
for line in open(RESULTS, encoding="utf-8"):
    r = json.loads(line)
    if r.get("status") != "ok":
        continue
    p = payloads.get(int(r["QuestionId"]))
    if not p:
        continue
    n += 1
    vt = vote_top(p["cand_map"])
    top1, gold = r["student_top_letter"], r["gold_letter"]
    rank = sorted(r["a4_ranking"], key=lambda x: -x.get("p_best", 0.0))
    p1 = rank[0].get("p_best", 0.0)
    p2 = rank[1].get("p_best", 0.0) if len(rank) > 1 else 0.0
    if top1 == vt:
        agree += 1
        agr_ok += (top1 == gold)
    elif (p1 - p2) < TAU:
        overridden += 1
        ovr_ok += (vt == gold)
    else:
        kept += 1
        kept_ok += (top1 == gold)

follow = agree + overridden
print(f"N={n}  TAU={TAU}")
print(f"  agree(学生本就选票数最高): {agree} = {agree/n:.4f}  acc={agr_ok/max(agree,1):.4f}")
print(f"  overridden(guard 改投票数): {overridden} = {overridden/n:.4f}  acc={ovr_ok/max(overridden,1):.4f}")
print(f"  kept(保留学生):            {kept} = {kept/n:.4f}  acc={kept_ok/max(kept,1):.4f}")
print(f"  => 最终选择=票数最高者: {follow} = {follow/n:.4f}")
