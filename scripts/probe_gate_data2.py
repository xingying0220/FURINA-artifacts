#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""深探 examinations / critiques / traj.ranking 内部字段"""
import json

with open("/root/autodl-tmp/teacher_trajectories_t3_retrieval.jsonl", encoding="utf-8") as f:
    for line in f:
        r = json.loads(line)
        if r.get("status") == "ok":
            t = r["trajectory"]
            if all(k in t for k in ["examinations", "critiques", "ranking"]):
                print("QuestionId:", r["QuestionId"])
                print("\n-- examinations.A --")
                print(json.dumps(t["examinations"]["A"], ensure_ascii=False, indent=1)[:800])
                print("\n-- critiques.A --")
                print(json.dumps(t["critiques"]["A"], ensure_ascii=False, indent=1)[:800])
                print("\n-- traj ranking (无票数 A4) --")
                print(json.dumps(t["ranking"], ensure_ascii=False, indent=1)[:800])
                break

# 同时看 a4 full 里 ranking 的 p_best 完整示例 + 检查是否有 >2 候选题
with open("/root/autodl-tmp/a4_votes_full_results.jsonl", encoding="utf-8") as f:
    seen = 0
    for line in f:
        r = json.loads(line)
        if len(r.get("ranking", [])) >= 3 and seen < 1:
            print("\n-- a4 full ranking (3+cands) --")
            print(json.dumps(r["ranking"], ensure_ascii=False, indent=1)[:800])
            seen += 1
