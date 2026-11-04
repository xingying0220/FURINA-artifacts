#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""对齐三种零票判定，逐题找出分歧"""
import glob, json
import pyarrow.parquet as pq
import pyarrow.compute as pc
import pyarrow as pa

PAYLOADS = "/root/autodl-tmp/teacher_payloads.jsonl"
A4 = "/root/autodl-tmp/a4_votes_full_results.jsonl"
VOTE_GLOB = "/root/autodl-tmp/data/20*.parquet"

qid2cand = {}
for line in open(PAYLOADS):
    d = json.loads(line)
    qid2cand[int(d["QuestionId"])] = d.get("cand_map", {})

stored = {}
for line in open(A4):
    d = json.loads(line)
    stored[int(d["qid"])] = d

need = sorted({int(a) for q in qid2cand for a in qid2cand[q].values()})
votes = {}
for fp in sorted(glob.glob(VOTE_GLOB)):
    t = pq.read_table(fp, columns=["Id", "PostTypeId", "Score"])
    t = t.filter(pc.and_(pc.equal(t["PostTypeId"], 2),
                         pc.is_in(t["Id"], value_set=pa.array(need))))
    votes.update(zip(t["Id"].to_pylist(), t["Score"].to_pylist()))

recomputed_zero = set()
for q, cm in qid2cand.items():
    tot = sum(int(votes.get(int(a), 0)) for a in cm.values())
    if tot <= 0:
        recomputed_zero.add(q)

stored_zero = {q for q, d in stored.items() if d.get("zero_vote")}

print(f"重算全零票: {len(recomputed_zero)}")
print(f"stored zero_vote: {len(stored_zero)}")
print(f"仅重算有(非stored): {len(recomputed_zero - stored_zero)}")
print(f"仅stored有(非重算): {len(stored_zero - recomputed_zero)}")

# stored zero_vote 的定义可能是 best_score==0 而非 total==0 —— 对两候选等价。
# 看分歧样例
for q in list(recomputed_zero - stored_zero)[:5]:
    cm = qid2cand[q]
    print("recomp-only:", q, {L: int(votes.get(int(a), 0)) for L, a in cm.items()})
for q in list(stored_zero - recomputed_zero)[:5]:
    cm = qid2cand[q]
    print("stored-only:", q, {L: int(votes.get(int(a), 0)) for L, a in cm.items()})

# 解释 calibrate 脚本 12266：它的 vmap 用 votes.get(aid) or 0；
# 差异可能来自 Id 类型（int64 vs int32）导致部分 is_in 未命中
# 直接检查 calibrate_pbest_votes 的过滤命中数口径：
print("\n候选总数:", len(need), "score命中:", len(votes))
