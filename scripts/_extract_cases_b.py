#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""补选 B 类案例：票数明确支持 gold、但学生（高置信度）选错。"""
import json, glob, pandas as pd

R = "/root/autodl-tmp"
res, pay = {}, {}
for line in open(f"{R}/student_combo_test_results.jsonl", encoding="utf-8"):
    if line.strip():
        r = json.loads(line)
        res[str(r["QuestionId"])] = r
for line in open(f"{R}/test_payloads.jsonl", encoding="utf-8"):
    if line.strip():
        p = json.loads(line)
        pay[str(p["QuestionId"])] = p

cand = []
for qid, r in res.items():
    if r.get("status") != "ok" or str(qid) not in pay:
        continue
    gold, stu, vt = r["gold_letter"], r["student_top_letter"], r.get("vote_top_letter")
    votes = r.get("votes") or {}
    if stu != gold and vt == gold and votes.get(gold, 0) >= 3 and votes.get(gold, 0) > votes.get(stu, 0):
        rank = r.get("a4_ranking") or []
        conf = next((x.get("p_best", 0) for x in rank if x.get("candidate") == stu), 0)
        cand.append((votes.get(gold, 0) - votes.get(stu, 0), conf, qid, r))
cand.sort(key=lambda t: (-t[1], t[0], -t[0]))
print("strict B pool:", len(cand))

need = {pay[qid]["accepted"] for _, _, qid, _ in cand[:8]} | \
       {pay[qid]["cand_map"][r["student_top_letter"]] for _, _, qid, r in cand[:8]}
bodies = {}
for f in sorted(glob.glob(f"{R}/data/*.parquet")):
    d = pd.read_parquet(f, columns=["Id", "Body"])
    for _, row in d[d["Id"].isin(need)].iterrows():
        bodies[int(row["Id"])] = str(row["Body"])

def clip(s, n=300):
    s = " ".join(str(s).split())
    return s[:n] + (" ..." if len(s) > n else "")

out = []
for margin, conf, qid, r in cand[:8]:
    p = pay[qid]
    out.append({
        "qid": qid, "votes": r["votes"], "gold": r["gold_letter"],
        "student": r["student_top_letter"], "conf": conf,
        "margin_votes_gold_minus_pick": margin,
        "ranking": r.get("a4_ranking"),
        "question": clip(p["user"], 420),
        "gold_body": clip(bodies.get(p["accepted"], ""), 320),
        "pick_body": clip(bodies.get(p["cand_map"].get(r["student_top_letter"], 0), ""), 320),
    })
json.dump(out, open(f"{R}/case_B_strict.json", "w"), ensure_ascii=False, indent=1)
print("wrote case_B_strict.json", len(out))
