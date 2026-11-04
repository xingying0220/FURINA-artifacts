#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""导出 multi_test 的 QuestionId 列表，供服务器过滤 A4 全量结果"""
import json
import pandas as pd

BASE = r"d:\SO\stackoverflow_agree_disagree_2years"
te = pd.read_parquet(f"{BASE}\\multi_splits\\multi_test_pairs.parquet")
qids = sorted(int(x) for x in te["QuestionId"].unique())
with open(f"{BASE}\\multi_test_qids.json", "w") as f:
    json.dump(qids, f)
print(f"exported {len(qids)} test question ids -> multi_test_qids.json")
