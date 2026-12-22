#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""抽取三类定性案例的候选（只读，输出 JSON 供人工挑选）。

A 学生判对 / 票数判错
B 学生判错 / 票数判对（另收高置信度错误）
C 生成侧 judge 认为学生答案优于采纳答案
"""
import json, glob, os, pandas as pd

R = "/root/autodl-tmp"
res = {}
for line in open(os.path.join(R, "student_combo_test_results.jsonl"), encoding="utf-8"):
    if line.strip():
        r = json.loads(line)
        res[str(r["QuestionId"])] = r
pay = {}
for line in open(os.path.join(R, "test_payloads.jsonl"), encoding="utf-8"):
    if line.strip():
        p = json.loads(line)
        pay[str(p["QuestionId"])] = p
print(f"results={len(res)} payloads={len(pay)}")

# ---- A / B 候选 ----
A, B = [], []
for qid, r in res.items():
    if r.get("status") != "ok" or str(qid) not in pay:
        continue
    gold, stu, votetop = r["gold_letter"], r["student_top_letter"], r.get("vote_top_letter")
    if stu == gold and votetop != gold:
        rank = r.get("a4_ranking") or []
        conf = next((x["p_best"] for x in rank if x["candidate"] == stu), 0)
        A.append((conf, qid, r))
    elif stu != gold and votetop == gold:
        rank = r.get("a4_ranking") or []
        conf = next((x["p_best"] for x in rank if x["candidate"] == stu), 0)
        B.append((conf, qid, r))
print(f"caseA pool={len(A)}  caseB pool={len(B)}")

# 取 A 中票数分歧最大的（票数越集中越有说服力），B 中置信度最高的
A.sort(key=lambda t: -(abs(t[2].get("vote_margin") or 0) + t[2]["votes"][t[2]["vote_top_letter"]]))
B.sort(key=lambda t: -t[0])
sel = {"A": A[:6], "B": B[:6]}

# ---- 生成侧 C ----
recs = {}
for line in open(os.path.join(R, "a4gen/records_expand300.jsonl"), encoding="utf-8"):
    if line.strip():
        r = json.loads(line)
        recs[str(r["QuestionId"])] = r
gates = {}
for line in open(os.path.join(R, "a4gen/gates_expand300.jsonl"), encoding="utf-8"):
    if line.strip():
        g = json.loads(line)
        gates[str(g["QuestionId"])] = g.get("scores") or {}

C = []
for qid, r in recs.items():
    sc = gates.get(qid, {})
    s1, s0 = sc.get("s1_single"), sc.get("s0_gold")
    if s1 is None or s0 is None:
        continue
    if s1 > s0:
        C.append((s1 - s0, qid, r, sc))
C.sort(key=lambda t: -t[0])
print(f"caseC pool={len(C)} (s1>s0)")

# ---- 取答案正文 ----
need_ids = set()
for _, qid, r in sel["A"] + sel["B"]:
    need_ids.update(pay[qid]["cand_map"].values())
    need_ids.add(pay[qid]["accepted"])

bodies, qtext = {}, {}
for f in sorted(glob.glob(os.path.join(R, "data/*.parquet"))):
    d = pd.read_parquet(f, columns=["Id", "PostTypeId", "Body", "Title"])
    hit = d[d["Id"].isin(need_ids)]
    for _, row in hit.iterrows():
        bodies[int(row["Id"])] = str(row["Body"])
    qd = d[d["PostTypeId"] == 1]
    for _, row in qd[qd["Id"].isin({int(k) for k in res})].head(0).iterrows():
        pass
print(f"bodies fetched={len(bodies)}")

def clip(s, n=260):
    s = " ".join(str(s).split())
    return s[:n] + (" ..." if len(s) > n else "")

out = {"A": [], "B": [], "C": []}
for conf, qid, r in sel["A"]:
    p = pay[qid]
    out["A"].append({
        "qid": qid, "votes": r["votes"], "vote_top": r["vote_top_letter"],
        "gold": r["gold_letter"], "student": r["student_top_letter"],
        "vote_margin": r.get("vote_margin"), "conf": conf,
        "a4_reason": [x.get("reason") for x in (r.get("a4_ranking") or [])][:3],
        "question": clip(p["user"], 400),
        "gold_body": clip(bodies.get(p["accepted"], ""), 300),
        "student_pick_body": clip(bodies.get(p["cand_map"].get(r["student_top_letter"], 0), ""), 300),
    })
for conf, qid, r in sel["B"]:
    p = pay[qid]
    out["B"].append({
        "qid": qid, "votes": r["votes"], "vote_top": r["vote_top_letter"],
        "gold": r["gold_letter"], "student": r["student_top_letter"], "conf": conf,
        "a4_reason": [x.get("reason") for x in (r.get("a4_ranking") or [])][:3],
        "question": clip(p["user"], 400),
        "gold_body": clip(bodies.get(p["accepted"], ""), 300),
        "student_pick_body": clip(bodies.get(p["cand_map"].get(r["student_top_letter"], 0), ""), 300),
    })
for dlt, qid, r, sc in C[:8]:
    out["C"].append({
        "qid": qid, "delta": round(dlt, 2), "s1": sc.get("s1_single"), "s0": sc.get("s0_gold"),
        "dims_draft": {"help": sc.get("d1_help_single"), "correct": sc.get("d2_correct_single")},
        "title": clip(r["title"], 240),
        "question": clip(r["body"], 300),
        "draft": clip(r["draft"], 420),
        "gold": clip(r["target"], 420),
    })

json.dump(out, open(os.path.join(R, "case_candidates.json"), "w"), ensure_ascii=False, indent=1)
print("wrote case_candidates.json  A/B/C =", len(out["A"]), len(out["B"]), len(out["C"]))
print("gold mismatch (A):", sum(1 for x in out["A"] if x["student"] == x["gold"]))
