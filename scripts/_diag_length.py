#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""量化生成侧"模型答案比人写答案长"的程度，并检查 judge 分数是否与长度相关。"""
import json, statistics, os

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "eval_human")
items = {}
for l in open(os.path.join(D, "blind_rating_items.jsonl"), encoding="utf-8"):
    if l.strip():
        o = json.loads(l)
        items[o["item_id"]] = o
keys = [json.loads(l) for l in open(os.path.join(D, "blind_rating_key.jsonl"), encoding="utf-8") if l.strip()]

MARK = "\n\nAnswer:\n"


def ans_len(t):
    i = t.find(MARK)
    return len(t[i + len(MARK):].strip()) if i >= 0 else len(t)


rows = []
for k in keys:
    if k["arm"] != "arm_gold":
        continue
    it = items[k["item_id"]]
    o1, o2 = ans_len(it["option_1"]), ans_len(it["option_2"])
    stu = o1 if k["option_1_source"] == "student" else o2
    gold = o1 if k["option_1_source"] == "gold" else o2
    rows.append((stu, gold))

stu = [r[0] for r in rows]
gld = [r[1] for r in rows]
print(f"n = {len(rows)} (arm_gold)")
print(f"student answer chars: mean {statistics.mean(stu):.0f}  median {statistics.median(stu):.0f}")
print(f"gold    answer chars: mean {statistics.mean(gld):.0f}  median {statistics.median(gld):.0f}")
print(f"student is longer in {100*sum(1 for a,b in zip(stu,gld) if a>b)/len(rows):.0f}% of items")
ratios = [a/b for a, b in zip(stu, gld) if b > 0]
print(f"ratio student/gold: median {statistics.median(ratios):.2f}  mean {statistics.mean(ratios):.2f}")
print(f"mean excess {statistics.mean([a-b for a,b in zip(stu,gld)]):.0f} chars")

# 分档：模型答案超过 1.5x / 2x 的比例（"一眼看出"的阈值感）
print(f"student > 1.5x gold: {100*sum(1 for a,b in zip(stu,gld) if a > 1.5*b)/len(rows):.0f}%")
print(f"student > 2x   gold: {100*sum(1 for a,b in zip(stu,gld) if a > 2*b)/len(rows):.0f}%")

# judge 分数是否随长度上升（站内相关性）
import math
def pearson(x, y):
    mx, my = statistics.mean(x), statistics.mean(y)
    num = sum((a-mx)*(b-my) for a, b in zip(x, y))
    den = math.sqrt(sum((a-mx)**2 for a in x) * sum((b-my)**2 for b in y))
    return num/den if den else float("nan")

s1 = [k["judge_s1_single"] for k in keys if k["arm"] == "arm_gold"]
s0 = [k["judge_s0_gold"] for k in keys if k["arm"] == "arm_gold"]
ok = [i for i, k in enumerate([k for k in keys if k["arm"] == "arm_gold"]) if s1[i] is not None and s0[i] is not None]
print(f"\nPearson(length(student), judge s1) = {pearson([stu[i] for i in ok], [s1[i] for i in ok]):+.3f}")
print(f"Pearson(length(gold),    judge s0) = {pearson([gld[i] for i in ok], [s0[i] for i in ok]):+.3f}")
dl = [stu[i]-gld[i] for i in ok]
ds = [s1[i]-s0[i] for i in ok]
print(f"Pearson(length gap, judge score gap s1-s0) = {pearson(dl, ds):+.3f}")
print(f"judge prefers longer one in {100*sum(1 for a,b in zip(dl,ds) if (a>0)==(b>0) and a!=0 and b!=0)/max(1,sum(1 for a,b in zip(dl,ds) if a!=0 and b!=0)):.0f}% of decisive items")
