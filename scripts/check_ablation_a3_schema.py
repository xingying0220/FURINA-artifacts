# -*- coding: utf-8 -*-
"""验证 ablation_config.py 的 A3 简化 schema 一致性"""
import sys
sys.path.insert(0, "scripts")
from ablation_config import compute_v4_ranking, SYS_FULL, SYS_V1, SYS_V2, SYS_V3, SYS_V4

# 1. V4 ranking（含异常数据防御）
r = compute_v4_ranking({"critiques": {
    "A": {"score": 4, "concern": "x"},
    "B": {"score": 2, "concern": "y"},
    "C": {},                      # 缺 score -> 默认 3
    "D": "bad",                   # 非 dict -> 默认 3
    "E": {"score": 99},           # 越界 -> 默认 3
}})
assert [c for c, s in r] == ["A", "C", "D", "E", "B"], r
assert r[0] == ("A", 4) and r[-1] == ("B", 2), r
print("v4_ranking OK:", r)

# 2. 三个变体 + full 的 A3 都用简化 schema
SIMPLE_SCHEMA = '{"score": 3, "concern": ""}'
for name, SYS in [("full", SYS_FULL), ("v1", SYS_V1), ("v2", SYS_V2), ("v4", SYS_V4)]:
    assert SIMPLE_SCHEMA in SYS["A3"], f"{name} A3 not simplified"
    assert "scores" not in SYS["A3"] or "single" in SYS["A3"], f"{name} A3 still six-dim"
    assert 'top_concern' not in SYS["A3"], f"{name} A3 still has top_concern"
print("A3 simplified schema OK in full/v1/v2/v4")

# 3. prompt 引用一致性（关键约束：删除被去掉模块的引用）
assert "A1 profile and A2 examinations" in SYS_FULL["A3"]
assert "A1 profile" not in SYS_V1["A3"] and "A2 examinations" in SYS_V1["A3"]
assert "A1 profile" in SYS_V2["A3"] and "A2 examinations" not in SYS_V2["A3"]
assert "weighing: timeliness" in SYS_FULL["A3"] and "weighing: timeliness" in SYS_V1["A3"]
assert "weighing: timeliness" in SYS_V2["A3"]
print("A3 prompt dependency refs OK (V1 no A1, V2 no A2)")

# 4. V3/V4 不含 A3 prompt（不重训 A3 或复用 full）
assert "A3" not in SYS_V3
assert SYS_V4["A3"] is SYS_FULL["A3"]
print("V3 no A3 / V4 reuse full A3 OK")

print("ALL CHECKS PASSED")
