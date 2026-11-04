#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""打印 A 类案例中「票数领先答案」与「采纳答案」的正文片段，核对论文描述。"""
import json, glob, pandas as pd

R = "/root/autodl-tmp"
res = {}
for line in open(f"{R}/student_combo_test_results.jsonl", encoding="utf-8"):
    if line.strip():
        r = json.loads(line)
        res[str(r["QuestionId"])] = r
pay = {}
for line in open(f"{R}/test_payloads.jsonl", encoding="utf-8"):
    if line.strip():
        p = json.loads(line)
        pay[str(p["QuestionId"])] = p

picks = ["79769936", "79456014", "79373294", "79220243"]
need = set()
for q in picks:
    p, r = pay[q], res[q]
    need.update([p["accepted"], p["cand_map"][r["vote_top_letter"]]])

bodies = {}
for f in sorted(glob.glob(f"{R}/data/*.parquet")):
    d = pd.read_parquet(f, columns=["Id", "Body"])
    for _, row in d[d["Id"].isin(need)].iterrows():
        bodies[int(row["Id"])] = str(row["Body"])

def clip(s, n=520):
    s = " ".join(str(s).replace("<p>", " ").replace("</p>", " ").split())
    return s[:n]


for q in picks:
    p, r = pay[q], res[q]
    print(f"\n================ {q}  votes={r['votes']} gold={r['gold_letter']} vote_top={r['vote_top_letter']}")
    print(f"[ACCEPTED {r['gold_letter']}]", clip(bodies.get(p["accepted"], "")))
    top_id = p["cand_map"][r["vote_top_letter"]]
    print(f"[TOP-VOTED {r['vote_top_letter']}]", clip(bodies.get(top_id, "")))
    print("[A4 ranking]", [(x.get("candidate"), x.get("p_best"), x.get("reason")) for x in (r.get("a4_ranking") or [])][:3])
