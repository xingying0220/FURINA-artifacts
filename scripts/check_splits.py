#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""检查 multi_splits 结构 + trajectory 数据集的 QuestionId 覆盖情况"""
import pandas as pd
import json

base = r"d:\SO\stackoverflow_agree_disagree_2years"

# 1. multi_splits 结构
for name in ["multi_train_pairs", "multi_val_pairs", "multi_test_pairs"]:
    df = pd.read_parquet(f"{base}\\multi_splits\\{name}.parquet")
    print(f"=== {name}: {len(df)} rows ===")
    print(f"cols: {list(df.columns)}")
    print(df.head(3))
    print()

# 2. trajectory 数据集 QuestionId（从服务器同步的本地文件找）
import os
for f in os.listdir(base):
    if "traj" in f.lower() and f.endswith(".jsonl"):
        print("local traj file:", f)
