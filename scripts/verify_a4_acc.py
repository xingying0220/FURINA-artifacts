#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""独立复核 A4 票数版教师准确率
直接重算 a4_votes_full_results.jsonl，不依赖任何旧脚本结论。
检查：总体 acc / 解析失败占比 / 与票数基线的逐题对比 / gold 字段口径 / 子人群
"""
import json
from collections import Counter

P = "/root/autodl-a4tmp_marker"  # 占位，下面改
P = "/root/autodl-tmp/a4_votes_full_results.jsonl"

rows = []
with open(P) as f:
    for line in f:
        rows.append(json.loads(line))

N = len(rows)
print(f"总行数: {N}")

# 1. 字段完整性
fields = Counter()
for r in rows:
    fields[tuple(sorted(r.keys()))] += 1
print("\n字段组合分布:")
for k, v in fields.items():
    print(f"  {v}: {k}")

# 2. gold 分布与 gold 是否可能为空
gold_vals = Counter(r.get("gold", "") for r in rows)
print(f"\ngold 取值分布: {dict(gold_vals)}")

# 3. top1 分布；空 top1 = 解析失败/出错
top1_vals = Counter(r.get("top1", "") for r in rows)
print(f"top1 取值分布: {dict(top1_vals)}")

n_empty = sum(1 for r in rows if not r.get("top1"))
n_error = sum(1 for r in rows if "error" in r)
print(f"\n空 top1（解析失败/异常，算错）: {n_empty}")
print(f"带 error 字段: {n_error}")

# 4. 总体 acc：两种口径
# 口径A：失败算错（论文口径）
acc_all = sum(1 for r in rows if r.get("top1") and r["top1"] == r["gold"]) / N
# 口径B：仅在成功解析的题上算（上界）
ok_rows = [r for r in rows if r.get("top1")]
acc_cond = sum(1 for r in ok_rows if r["top1"] == r["gold"]) / len(ok_rows)
print(f"\nacc（失败算错，全 N={N}）: {acc_all:.4f}")
print(f"acc（仅成功解析的 {len(ok_rows)} 题）: {acc_cond:.4f}")

# 5. 票数基线重算 & 逐题配对
n_v = 0
v_correct = 0
a4_correct_on_v = 0
both_right = both_wrong = a4_only = v_only = 0
for r in rows:
    vt = r.get("vote_top1", "")
    if not vt:
        continue
    n_v += 1
    a4_ok = bool(r.get("top1")) and r["top1"] == r["gold"]
    v_ok = bool(r.get("vote_correct"))
    # 直接用 gold 重算，不信任 stored correct
    v_ok = (vt == r["gold"])
    if v_ok: v_correct += 1
    if a4_ok: a4_correct_on_v += 1
    if a4_ok and v_ok: both_right += 1
    elif a4_ok and not v_ok: a4_only += 1
    elif not a4_ok and v_ok: v_only += 1
    else: both_wrong += 1

print(f"\n票数有效题: {n_v}")
print(f"票数 acc: {v_correct/n_v:.4f}")
print(f"A4   acc（同子集）: {a4_correct_on_v/n_v:.4f}")
print(f"配对四格: 都对={both_right} 都错={both_wrong} 仅A4对={a4_only} 仅票数对={v_only}")
# 符号检验 / McNemar
print(f"净增益（a4_only - v_only）= {a4_only - v_only} 题")

# 6. 子人群：零票 / 非零票
for name, key in [("零票", "zero_vote")]:
    sub = [r for r in rows if r.get(key)]
    if sub:
        a = sum(1 for r in sub if r.get("top1") == r["gold"]) / len(sub)
        vv = [r for r in sub if r.get("vote_top1")]
        va = sum(1 for r in vv if r["vote_top1"] == r["gold"]) / len(vv) if vv else float("nan")
        print(f"{name}: n={len(sub)}  A4={a:.4f}  vote={va:.4f}")

sub = [r for r in rows if not r.get("zero_vote")]
a = sum(1 for r in sub if r.get("top1") == r["gold"]) / len(sub)
vv = [r for r in sub if r.get("vote_top1")]
va = sum(1 for r in vv if r["vote_top1"] == r["gold"]) / len(vv)
print(f"非零票: n={len(sub)}  A4={a:.4f}  vote={va:.4f}")

# 7. ranking 是否有可疑：p_best 和 top1 是否一致（top1 是否真为 p_best 最大者）
mismatch = 0
for r in rows:
    ranking = r.get("ranking") or []
    if ranking:
        mx = max(ranking, key=lambda x: x.get("p_best", 0)).get("candidate")
        if r.get("top1") and mx != r["top1"]:
            mismatch += 1
print(f"\ntop1 不是 ranking 中 p_best 最大者的题数: {mismatch}")
