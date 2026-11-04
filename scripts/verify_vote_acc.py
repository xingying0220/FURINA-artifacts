#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""独立复核票数基线准确率（从 parquet 原始 Score 重算）
不使用 a4_votes_full_results.jsonl 里预存的 vote_top1/vote_correct。
两种分母：全量（含零票） vs 票数有效子集（至少一票）；并拆解同票影响。
"""
import glob, json
import numpy as np
import pyarrow.parquet as pq
import pyarrow.compute as pc
import pyarrow as pa

PAYLOADS = "/root/autodl-tmp/teacher_payloads.jsonl"
A4 = "/root/autodl-tmp/a4_votes_full_results.jsonl"
VOTE_GLOB = "/root/autodl-tmp/data/20*.parquet"

# 1. qid -> (cand_map, gold)
qid2cand = {}
with open(PAYLOADS) as f:
    for line in f:
        d = json.loads(line)
        qid2cand[int(d["QuestionId"])] = d.get("cand_map", {})
qid2gold = {}
with open(A4) as f:
    for line in f:
        d = json.loads(line)
        qid2gold[int(d["qid"])] = d["gold"]

common = sorted(set(qid2cand) & set(qid2gold))
print(f"题目数: {len(common)}")

# 2. 从 parquet 取这些候选答案的 Score
need = sorted({int(a) for q in common for a in qid2cand[q].values()})
votes = {}
for fp in sorted(glob.glob(VOTE_GLOB)):
    t = pq.read_table(fp, columns=["Id", "PostTypeId", "Score"])
    t = t.filter(pc.and_(pc.equal(t["PostTypeId"], 2),
                         pc.is_in(t["Id"], value_set=pa.array(need))))
    votes.update(zip(t["Id"].to_pylist(), t["Score"].to_pylist()))
print(f"候选答案数: {len(need)}, 命中 Score: {len(votes)}")

# 3. 逐题重算
buckets = {
    "all": {"n": 0, "ok": 0},
    "has_vote": {"n": 0, "ok": 0},
    "zero_all": {"n": 0, "ok": 0},
    "tie_nonzero": {"n": 0, "ok": 0},
    "unique_top": {"n": 0, "ok": 0},
}
tie_gold_dist = {"A": 0, "B": 0, "C": 0}
tie_let_dist = {"A": 0, "B": 0, "C": 0}
missing_score = 0

for q in common:
    gold = qid2gold[q]
    vmap = {L: int(votes.get(int(a))) if int(a) in votes else None
            for L, a in qid2cand[q].items()}
    if any(v is None for v in vmap.values()):
        missing_score += 1
    vmap = {L: (v if v is not None else 0) for L, v in vmap.items()}
    total = sum(vmap.values())
    # 规则：最高票；同票字母序最前
    top = max(sorted(vmap), key=lambda L: vmap[L])
    mx = vmap[top]
    is_zero = (total == 0)
    n_at_max = sum(1 for v in vmap.values() if v == mx)
    is_tie = (n_at_max > 1)

    buckets["all"]["n"] += 1
    buckets["all"]["ok"] += (top == gold)
    if is_zero:
        buckets["zero_all"]["n"] += 1
        buckets["zero_all"]["ok"] += (top == gold)
    else:
        buckets["has_vote"]["n"] += 1
        buckets["has_vote"]["ok"] += (top == gold)
    if is_tie and not is_zero:
        buckets["tie_nonzero"]["n"] += 1
        buckets["tie_nonzero"]["ok"] += (top == gold)
        tie_gold_dist[gold] += 1
        tie_let_dist[top] += 1
    if not is_tie and not is_zero:
        buckets["unique_top"]["n"] += 1
        buckets["unique_top"]["ok"] += (top == gold)

print(f"\nScore 缺失被当 0 的答案: {missing_score}")
for k, b in buckets.items():
    print(f"{k:12s}: n={b['n']:6d}  acc={b['ok']/b['n']:.4f}" if b["n"] else f"{k}: n=0")

print(f"\n非零同票时 gold 分布: {tie_gold_dist}")
print(f"非零同票时 字母序选中分布: {tie_let_dist}")

# 4. 若同票随机打破（而非总选字母序最前）的期望
tie_n = buckets["tie_nonzero"]["n"]
# gold 在并列者中出现比例的近似：用字母序规则的命中是上界，随机≈0.5
print(f"非零同票随机打破的期望 acc ≈ 0.5（2 候选并列）")
