#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""定论：四种分母下的票数 acc"""
import glob, json
import pyarrow.parquet as pq
import pyarrow.compute as pc
import pyarrow as pa

qid2cand = {}
for line in open("/root/autodl-tmp/teacher_payloads.jsonl"):
    d = json.loads(line)
    qid2cand[int(d["QuestionId"])] = d.get("cand_map", {})
qid2gold = {}
for line in open("/root/autodl-tmp/a4_votes_full_results.jsonl"):
    d = json.loads(line)
    qid2gold[int(d["qid"])] = d["gold"]

need = sorted({int(a) for cm in qid2cand.values() for a in cm.values()})
votes = {}
for fp in sorted(glob.glob("/root/autodl-tmp/data/20*.parquet")):
    t = pq.read_table(fp, columns=["Id", "PostTypeId", "Score"])
    t = t.filter(pc.and_(pc.equal(t["PostTypeId"], 2),
                         pc.is_in(t["Id"], value_set=pa.array(need))))
    votes.update(zip(t["Id"].to_pylist(), t["Score"].to_pylist()))

groups = {"all": [], "total_gt0": [], "best_gt0": []}
for q, cm in qid2cand.items():
    if q not in qid2gold:
        continue
    vmap = {L: int(votes.get(int(a), 0)) for L, a in cm.items()}
    top = max(sorted(vmap), key=lambda L: vmap[L])
    ok = top == qid2gold[q]
    tot, best = sum(vmap.values()), vmap[top]
    groups["all"].append(ok)
    if tot > 0: groups["total_gt0"].append(ok)
    if best > 0: groups["best_gt0"].append(ok)

for k, v in groups.items():
    print(f"{k:10s}: n={len(v):6d}  acc={sum(v)/len(v):.4f}")
