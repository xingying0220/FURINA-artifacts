#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""A5 新数据自检（不加载模型，纯文件扫描）：
- train/val 数量
- user 中 A1 画像块与检索案例块覆盖率
失败则退出码 1。
"""
import json, sys

d = sys.argv[1]
ok = True
for split, min_n in (("train", 13000), ("val", 500)):
    n = 0
    p_block = c_block = 0
    for line in open(f"{d}/A5_{split}.jsonl", encoding="utf-8"):
        r = json.loads(line)
        user = r["messages"][1]["content"]
        n += 1
        p_block += "[A1 Profile Report]" in user
        c_block += "[Retrieved Solved Cases]" in user
    cov_p = p_block / max(n, 1)
    cov_c = c_block / max(n, 1)
    print(f"[{split}] n={n} profile_block={cov_p:.3f} cases_block={cov_c:.3f}")
    if n < min_n or cov_p < 0.99 or cov_c < 0.99:
        ok = False
print("CHECK PASS" if ok else "CHECK FAIL")
sys.exit(0 if ok else 1)
