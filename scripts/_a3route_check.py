# -*- coding: utf-8 -*-
"""离线校验 --a3_route votes 的分段判定：count 零票/并列/唯一最高票"""
import json, random
import pandas as pd

VAL_PAYLOADS = "/root/autodl-tmp/val_payloads.jsonl"
PARQUETS = ["/root/autodl-tmp/data/2024.parquet",
            "/root/autodl-tmp/data/2025.parquet",
            "/root/autodl-tmp/data/2026.parquet"]
N = 1858
SEED = 42

score = {}
for pq in PARQUETS:
    df = pd.read_parquet(pq, columns=["Id", "Score"])
    for i, s in zip(df["Id"], df["Score"]):
        score[int(i)] = int(s)

items = [json.loads(l) for l in open(VAL_PAYLOADS, encoding="utf-8")]
rng = random.Random(SEED)
rng.shuffle(items)
items = items[:N]

zero = tied = uniq = 0
inj = 0
for it in items:
    cm = it.get("cand_map", {})
    vv = [int(score.get(int(aid), 0)) for aid in cm.values()]
    mx = max(vv) if vv else 0
    n_top = sum(1 for v in vv if v == mx)
    if mx == 0:
        zero += 1
    elif n_top >= 2:
        tied += 1
    else:
        uniq += 1
    inject = not (mx > 0 and n_top == 1)
    inj += inject

print(f"N={len(items)}")
print(f"  zero(votes all 0)     = {zero}")
print(f"  tied(>=2 share max)   = {tied}")
print(f"  unique_top(1 max)     = {uniq}")
print(f"  => A3 injected (route) = {inj}  ({inj/len(items):.4f})")
