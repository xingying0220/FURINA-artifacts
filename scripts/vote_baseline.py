#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""计算票数基线在同评测集上的 acc"""
import json, pandas as pd, sys

# 加载 parquet（答案 ID -> Score）
score_map = {}
for year in [2024, 2025, 2026]:
    df = pd.read_parquet(f"/root/autodl-tmp/data/{year}.parquet")
    for _, row in df[df["PostTypeId"] == 2].iterrows():
        score_map[int(row["Id"])] = int(row["Score"])
    print(f"  {year}: {len(df[df['PostTypeId']==2])} answers loaded")

print(f"total answers with scores: {len(score_map)}")

# 加载 payloads
qid2cand = {}
qid2gold = {}
with open("/root/autodl-tmp/teacher_payloads.jsonl", encoding="utf-8") as f:
    for line in f:
        try:
            r = json.loads(line)
            qid = int(r["QuestionId"])
            qid2cand[qid] = r.get("cand_map", {})
            qid2gold[qid] = r.get("gold_letter")
        except:
            continue

print(f"payloads: {len(qid2cand)}")

# 加载评测结果（只取这些 qid）
eval_qids = set()
with open("/root/autodl-tmp/student_t1_a3fix_val_results.jsonl", encoding="utf-8") as f:
    for line in f:
        try:
            r = json.loads(line)
            eval_qids.add(int(r["QuestionId"]))
        except:
            continue

print(f"eval qids: {len(eval_qids)}")

# 票数基线
vote_correct = 0
vote_total = 0
zero_vote = 0  # 票数<=0 的题

for qid in eval_qids:
    cand_map = qid2cand.get(qid, {})
    gold = qid2gold.get(qid)
    if not cand_map or not gold:
        continue

    # 找最高票
    best_letter = None
    best_score = -999
    total_votes = 0
    for letter, aid in cand_map.items():
        s = score_map.get(int(aid), 0)
        total_votes += s
        if s > best_score:
            best_score = s
            best_letter = letter

    if total_votes <= 0:
        zero_vote += 1

    vote_total += 1
    if best_letter == gold:
        vote_correct += 1

print(f"\n=== 票数基线（同 1858 评测集）===")
print(f"vote_total={vote_total} vote_correct={vote_correct} vote_acc={vote_correct/vote_total:.4f}")
print(f"zero_vote_questions={zero_vote} ({zero_vote/vote_total:.1%})")

# 非零票子集
nz_correct = 0
nz_total = 0
for qid in eval_qids:
    cand_map = qid2cand.get(qid, {})
    gold = qid2gold.get(qid)
    if not cand_map or not gold:
        continue
    total_votes = sum(score_map.get(int(aid), 0) for aid in cand_map.values())
    if total_votes <= 0:
        continue
    best_letter = max(cand_map, key=lambda l: score_map.get(int(cand_map[l]), 0))
    nz_total += 1
    if best_letter == gold:
        nz_correct += 1

print(f"\n非零票子集: vote_acc={nz_correct/nz_total:.4f} (n={nz_total})")

# 零票子集
z_correct = 0
z_total = 0
for qid in eval_qids:
    cand_map = qid2cand.get(qid, {})
    gold = qid2gold.get(qid)
    if not cand_map or not gold:
        continue
    total_votes = sum(score_map.get(int(aid), 0) for aid in cand_map.values())
    if total_votes > 0:
        continue
    z_total += 1
    # 零票题：随机选第一个
    best_letter = list(cand_map.keys())[0]
    if best_letter == gold:
        z_correct += 1

print(f"零票子集: vote_acc={z_correct/z_total:.4f} (n={z_total})" if z_total else "零票子集: n=0")

# 学生在非零票子集上的 acc
student_recs = []
with open("/root/autodl-tmp/student_t1_a3fix_val_results.jsonl", encoding="utf-8") as f:
    for line in f:
        try:
            student_recs.append(json.loads(line))
        except:
            continue

nz_qids = set()
for qid in eval_qids:
    cand_map = qid2cand.get(qid, {})
    if not cand_map:
        continue
    total_votes = sum(score_map.get(int(aid), 0) for aid in cand_map.values())
    if total_votes > 0:
        nz_qids.add(qid)

nz_s_correct = sum(1 for r in student_recs if int(r["QuestionId"]) in nz_qids and r.get("correct"))
nz_s_total = sum(1 for r in student_recs if int(r["QuestionId"]) in nz_qids and r.get("status") == "ok")
print(f"\n学生在非零票子集: acc={nz_s_correct/nz_s_total:.4f} (n={nz_s_total})")
