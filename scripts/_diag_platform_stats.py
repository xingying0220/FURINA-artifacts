#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""平台统计：SO 上收到 >=2 个答案的问题占比（以及 >=1 的占比）。"""
import glob, pandas as pd

files = sorted(glob.glob("/root/autodl-tmp/data/*.parquet"))
n_q = n_ge1 = n_ge2 = 0
for f in files:
    d = pd.read_parquet(f, columns=["PostTypeId", "AnswerCount"])
    q = d[d["PostTypeId"] == 1]["AnswerCount"].dropna()
    n_q += len(q)
    n_ge1 += int((q >= 1).sum())
    n_ge2 += int((q >= 2).sum())
    print(f"{f.split('/')[-1]}: questions={len(q)} ge1={int((q>=1).sum())} ge2={int((q>=2).sum())}")

print(f"\nTOTAL questions={n_q}")
print(f"with >=1 answer: {100*n_ge1/n_q:.1f}%")
print(f"with >=2 answers: {100*n_ge2/n_q:.1f}%")
