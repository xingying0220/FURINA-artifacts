# -*- coding: utf-8 -*-
"""选择性路由分析: 在 routed=313 题上, 按 vote_margin / A4置信度 分桶,
比较 跟票(vtop) vs A4原答(pre) 的准确率, 寻找最优 route_t 或置信度门限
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
    p1 = rk[0].get("p_best")
    if pre is None:
        continue
    routed.append(dict(q=q, gold=s["gold_letter"], vtop=s.get("vote_top_letter"),
                       pre=pre, p1=p1 if isinstance(p1, (int, float)) else 0.5,
                       margin=s.get("vote_margin") or 0.0))

print(f"routed n={len(routed)}")
print(f"overall: vtop_acc={sum(r['vtop']==r['gold'] for r in routed)/len(routed):.4f}  "
      f"pre_acc={sum(r['pre']==r['gold'] for r in routed)/len(routed):.4f}")

def bucket(rows, key, edges, name):
    print(f"\n按 {name} 分桶:")
    for lo, hi in zip(edges[:-1], edges[1:]):
        sub = [r for r in rows if lo <= r[key] < hi]
        if not sub:
            continue
        va = sum(r["vtop"] == r["gold"] for r in sub)
        pa = sum(r["pre"] == r["gold"] for r in sub)
        n = len(sub)
        print(f"  [{lo:.2f},{hi:.2f}): n={n:4d}  vtop={va:3d}({va/n:.3f})  "
              f"pre={pa:3d}({pa/n:.3f})  net(vtop-pre)={va-pa:+3d}")

bucket(routed, "margin", [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.01], "vote_margin")
bucket(routed, "p1", [0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 1.01], "A4 p_best(原答置信)")

# 组合: margin>=0.5 或 p1<0.75 才路由 等策略模拟
print("\n策略模拟 (在 routed 题上; 未路由的按 pre 计):")
def sim(cond, name):
    va = pa = 0
    for r in routed:
        if cond(r):
            va += r["vtop"] == r["gold"]
        else:
            pa += r["pre"] == r["gold"]
    tot = va + pa
    base = sum(r["vtop"] == r["gold"] for r in routed)
    print(f"  {name:34s}: correct={tot:3d} vs 全路由={base:3d}  delta={tot-base:+3d} "
          f"({(tot-base)/1857:+.4f} acc)")

sim(lambda r: True, "全部路由(现状)")
sim(lambda r: r["margin"] >= 0.4, "仅 margin>=0.4 路由")
sim(lambda r: r["margin"] >= 0.5, "仅 margin>=0.5 路由")
sim(lambda r: r["margin"] >= 0.6, "仅 margin>=0.6 路由")
sim(lambda r: r["p1"] < 0.7, "仅 p_best<0.7 路由")
sim(lambda r: r["p1"] < 0.75, "仅 p_best<0.75 路由")
sim(lambda r: r["p1"] < 0.8, "仅 p_best<0.8 路由")
sim(lambda r: r["margin"] >= 0.5 or r["p1"] < 0.7, "margin>=0.5 或 p_best<0.7")
sim(lambda r: r["margin"] >= 0.4 or r["p1"] < 0.6, "margin>=0.4 或 p_best<0.6")
sim(lambda r: False, "全部不路由")
