#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
消融：w/o A4 —— 不使用仲裁器，用简单 fallback 决策：
  1) A2 code_verifiable=pass 的候选中，票数最高者；
  2) 若无 pass，全部候选中票数最高者。
输入：A2 阶段缓存（stage_cache/combo_A2.jsonl）+ val payloads + parquet 票数。
"""
import argparse
import json
import os

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--a2_cache", default="/root/autodl-tmp/stage_cache/combo_A2.jsonl")
ap.add_argument("--payloads", default="/root/autodl-tmp/val_payloads.jsonl")
ap.add_argument("--data_glob", default="/root/autodl-tmp/data/{2024,2025,2026}.parquet")
ap.add_argument("--out", default="/root/autodl-tmp/ablation/student_woA4.jsonl")
args = ap.parse_args()

# 票数
score = {}
for y in (2024, 2025, 2026):
    df = pd.read_parquet(f"/root/autodl-tmp/data/{y}.parquet", columns=["Id", "Score"])
    score.update(dict(zip(df["Id"].tolist(), df["Score"].tolist())))

# payloads
payload = {}
with open(args.payloads, encoding="utf-8") as f:
    for line in f:
        r = json.loads(line)
        payload[str(r["QuestionId"])] = r

# A2 缓存
a2 = {}
with open(args.a2_cache, encoding="utf-8") as f:
    for line in f:
        r = json.loads(line)
        a2[str(r["QuestionId"])] = r.get("parsed")


def pick(cand_map, exams):
    votes = {}
    for c, aid in (cand_map or {}).items():
        try:
            votes[c] = int(score.get(int(aid), 0))
        except Exception:
            votes[c] = 0
    passes = set()
    if exams and exams.get("examinations"):
        for c, e in exams["examinations"].items():
            if isinstance(e, dict) and e.get("code_verifiable") == "pass":
                passes.add(c)
    pool = [c for c in votes if c in passes] if passes else list(votes.keys())
    # 票数最高，平票时按候选字母稳定排序
    best = max(pool, key=lambda c: (votes[c], -ord(c)))
    return best, votes, sorted(passes)


os.makedirs(os.path.dirname(args.out), exist_ok=True)
n = c = 0
with open(args.out, "w", encoding="utf-8") as f:
    for qid, p in payload.items():
        exams = a2.get(qid)
        cand_map = p.get("cand_map") or {}
        if not cand_map:
            continue
        top, votes, passes = pick(cand_map, exams)
        gold = p.get("gold_letter")
        ok = top == gold
        n += 1
        c += ok
        f.write(json.dumps({
            "QuestionId": qid, "gold_letter": gold,
            "student_top_letter": top, "correct": ok,
            "votes": votes, "a2_pass": passes,
        }, ensure_ascii=False) + "\n")

print(f"[woA4] n={n} acc={c/n:.4f} ({c})")
