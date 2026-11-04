import sys
sys.path.insert(0, "/root/autodl-tmp/scripts")
import prepare_sft_data_t3 as m

# 用例1: 教师ranking含票数top1
r = m.route_target_ranking(
    [{"candidate": "A", "p_best": 0.5, "reason": "fixes X"},
     {"candidate": "B", "p_best": 0.3, "reason": "unclear"}],
    {"A": 4, "B": 1, "C": 0}, 0.6)
print("case1:", r)
assert r[0]["candidate"] == "A" and r[0]["p_best"] >= 0.72, "top1 should be vote top"
assert abs(sum(x["p_best"] for x in r) - 1.0) < 0.01, "p_best must sum to 1"
assert r[0]["p_best"] - r[1]["p_best"] >= 0.15, "top gap >= 0.15"

# 用例2: 教师ranking不含票数top1(C是票数top)
r2 = m.route_target_ranking(
    [{"candidate": "A", "p_best": 0.6, "reason": "teacher pick"},
     {"candidate": "B", "p_best": 0.25, "reason": "ok"}],
    {"A": 1, "B": 2, "C": 5}, 0.5)
print("case2:", r2)
assert r2[0]["candidate"] == "C"
assert set(x["candidate"] for x in r2) == {"A", "B", "C"}, "must include all candidates"

# 用例3: 单候选票数
r3 = m.route_target_ranking(
    [{"candidate": "A", "p_best": 0.9, "reason": "only"}],
    {"A": 7}, 1.0)
print("case3:", r3)
assert r3[0]["candidate"] == "A" and r3[0]["p_best"] == 1.0

# 用例4: margin=0.3 边界
r4 = m.route_target_ranking(
    [{"candidate": "A", "p_best": 0.5, "reason": "x"},
     {"candidate": "B", "p_best": 0.5, "reason": "y"}],
    {"A": 3, "B": 1}, 0.3333)
print("case4:", r4)
assert r4[0]["candidate"] == "A" and r4[0]["p_best"] == 0.72

print("ALL PASS")
