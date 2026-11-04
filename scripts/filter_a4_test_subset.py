#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""从 A4 全量结果过滤出 multi_test 子集，算 A4 acc + 票数 acc（同 test 集，分场景）"""
import json
import numpy as np

TEST_QIDS = "/root/autodl-tmp/multi_test_qids.json"
A4_RESULTS = "/root/autodl-tmp/a4_votes_full_results.jsonl"

with open(TEST_QIDS) as f:
    test_ids = set(json.load(f))
print(f"test set: {len(test_ids)} questions")

rows = []
with open(A4_RESULTS, encoding="utf-8") as f:
    for line in f:
        try:
            r = json.loads(line)
        except Exception:
            continue
        qid = int(r.get("QuestionId", -1))
        if qid in test_ids:
            rows.append(r)

print(f"matched: {len(rows)} rows in test subset")

a4c = a4t = vc = vt = 0
recs = []
for r in rows:
    if not r.get("correct") is None and "correct" in r:
        a4t += 1
        a4c += int(r["correct"])
    if "vote_correct" in r:
        vt += 1
        vc += int(r["vote_correct"])
    # 场景：从 ranking 长度和 vote info 无法直接判断，需要 votes；若有保存
    recs.append(r)

print(f"\n=== test subset ({len(rows)} matched) ===")
print(f"A4 acc:       {a4c}/{a4t} = {a4c/a4t:.4f}" if a4t else "no A4 acc fields")
print(f"Vote acc:     {vc}/{vt} = {vc/vt:.4f}" if vt else "no vote fields")

# 检查可用字段
if rows:
    print("\navailable keys:", sorted(rows[0].keys()))
