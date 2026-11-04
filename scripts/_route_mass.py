# -*- coding: utf-8 -*-
"""路由 × 票数体量分析: margin 不考虑总票数, 1:0 与 10:2 的 margin 都是 1.0
检验: 低票量题上 A4 内容判断是否优于弱共识
"""
import json

STU = "/root/autodl-tmp/ablation/student_full_single.jsonl"

stu = {}
for line in open(STU, encoding="utf-8"):
    r = json.loads(line)
    if r.get("status") == "ok" and r.get("student_top_letter"):
        stu[int(r["QuestionId"])] = r

routed = []
for q, s in stu.items():
    if not s.get("routed"):
        continue
    rk = s.get("a4_ranking") or []
    if not rk:
        continue
    pre = rk[0].get("candidate")
    if pre is None:
        continue
    votes = s.get("votes") or {}
    vtop = s.get("vote_top_letter")
    routed.append(dict(gold=s["gold_letter"], vtop=vtop, pre=pre,
                       top_votes=votes.get(vtop, 0),
                       total=sum(votes.values()),
                       margin=s.get("vote_margin") or 0.0))

n = len(routed)
base = sum(r["vtop"] == r["gold"] for r in routed)
print(f"routed n={n}  全路由对={base}")

print("\n按 vtop 得票数分桶:")
for lo, hi in [(0, 1), (1, 2), (2, 3), (3, 5), (5, 10), (10, 1000)]:
    sub = [r for r in routed if lo < r["top_votes"] <= hi]
    if not sub:
        continue
    va = sum(r["vtop"] == r["gold"] for r in sub)
    pa = sum(r["pre"] == r["gold"] for r in sub)
    print(f"  top_votes({lo},{hi}]: n={len(sub):4d}  vtop={va:3d}({va/len(sub):.3f})  "
          f"pre={pa:3d}({pa/len(sub):.3f})  net={va-pa:+3d}")

print("\n按总票数分桶:")
for lo, hi in [(-1000, 1), (1, 2), (2, 4), (4, 8), (8, 20), (20, 10000)]:
    sub = [r for r in routed if lo < r["total"] <= hi]
    if not sub:
        continue
    va = sum(r["vtop"] == r["gold"] for r in sub)
    pa = sum(r["pre"] == r["gold"] for r in sub)
    print(f"  total({lo},{hi}]: n={len(sub):4d}  vtop={va:3d}({va/len(sub):.3f})  "
          f"pre={pa:3d}({pa/len(sub):.3f})  net={va-pa:+3d}")

print("\n策略模拟:")
def sim(cond, name):
    tot = sum((r["vtop"] == r["gold"]) if cond(r) else (r["pre"] == r["gold"]) for r in routed)
    print(f"  {name:36s}: correct={tot:3d} vs 全路由={base:3d}  delta={tot-base:+3d} "
          f"({(tot-base)/1857:+.4f})")

sim(lambda r: True, "全部路由(现状)")
sim(lambda r: r["top_votes"] >= 2, "仅 top_votes>=2 路由")
sim(lambda r: r["top_votes"] >= 3, "仅 top_votes>=3 路由")
sim(lambda r: r["top_votes"] >= 4, "仅 top_votes>=4 路由")
sim(lambda r: r["top_votes"] >= 5, "仅 top_votes>=5 路由")
sim(lambda r: r["total"] >= 3, "仅 total>=3 路由")
sim(lambda r: r["total"] >= 5, "仅 total>=5 路由")
sim(lambda r: r["top_votes"] >= 2 and r["margin"] >= 0.3, "top>=2 且 margin>=0.3")
sim(lambda r: r["top_votes"] >= 3 and r["margin"] >= 0.3, "top>=3 且 margin>=0.3")
