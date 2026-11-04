#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""检查 parquet 列结构，为 baseline 特征设计做准备"""
import pandas as pd

for pq in [r"d:\SO\stackoverflow_agree_disagree_2years\2024.parquet"]:
    df = pd.read_parquet(pq)
    print(f"=== {pq} ===")
    print(f"rows: {len(df)}")
    print(f"cols: {list(df.columns)}")
    print("\ndtypes:")
    print(df.dtypes)
    print("\nsample row (truncated):")
    for c in df.columns:
        v = df.iloc[0][c]
        s = str(v)
        print(f"  {c}: {s[:120]}")
