# -*- coding: utf-8 -*-
"""在 3ep full_single 结果上检验: 按 margin 门限退守到票数, 能否提升 acc
Rule A: margin <= th  -> 用票数(模型不确定时看票数)
Rule B: margin >= th  -> 用票数(用户提的: margin大时看票数)
数据: ablation/student_full_single.jsonl (n=1858, 3ep 主配置)
"""
import json
from collections import defaultdict

PATH = "/root/autodl-tmp/ablation/student_full_single.jsonl"


def load(p):
    rows = []
    for line in open(p, encoding="utf-8"):
        r = json.loads(line)
        if r.get("status") == "ok" and "student_top_letter" in r:
            rows.append(r)
    return rows


def margin_of(r):
    rk = r.get("a4_ranking") or []
    ps = sorted([float(x.get("p_best", 0)) for x in rk], reverse=True)
    if len(ps) >= 2:
        return ps[0] - ps[1]
    return 1.0


rows = load(PATH)
n = len(rows)
print(f"n={n}")

base_model = sum(1 for r in rows if r["student_top_letter"] == r["gold_letter"]) / n
base_votes = sum(1 for r in rows if r["vote_top_letter"] == r["gold_letter"]) / n
print(f"model_acc={base_model:.4f}  votes_acc={base_votes:.4f}")

# 分歧率
diff = sum(1 for r in rows if r["student_top_letter"] != r["vote_top_letter"])
print(f"model!=votes: {diff} ({diff/n:.1%})")

# ---- 分段: margin 桶 ----
buckets = [(0.0, 0.15), (0.15, 0.30), (0.30, 0.45), (0.45, 0.60), (0.60, 0.80), (0.80, 1.01)]
print("\n| margin桶 | n | model_acc | votes_acc | 谁赢 |")
print("|---|---|---|---|---|")
for lo, hi in buckets:
    sub = [r for r in rows if lo <= margin_of(r) < hi]
    if not sub:
        continue
    m = sum(1 for r in sub if r["student_top_letter"] == r["gold_letter"]) / len(sub)
    v = sum(1 for r in sub if r["vote_top_letter"] == r["gold_letter"]) / len(sub)
    win = "votes" if v > m else ("model" if m > v else "tie")
    print(f"| [{lo:.2f},{hi:.2f}) | {len(sub)} | {m:.4f} | {v:.4f} | {win} |")


def eval_rule(rows, th, mode):
    """mode='le': margin<=th 时退守票数; mode='ge': margin>=th 时退守票数"""
    ok = 0
    gain, loss = 0, 0
    for r in rows:
        mg = margin_of(r)
        st, vt, gd = r["student_top_letter"], r["vote_top_letter"], r["gold_letter"]
        use_votes = False
        if st != vt:
            use_votes = (mg <= th) if mode == "le" else (mg >= th)
        pick = vt if use_votes else st
        if pick == gd:
            ok += 1
        if use_votes:
            if vt == gd and st != gd:
                gain += 1
            elif st == gd and vt != gd:
                loss += 1
    return ok / len(rows), gain, loss, gain - loss


print("\n=== Rule A: margin<=th 退守票数 (现有 guard 方向) ===")
bestA = None
for i in range(0, 19):
    th = i * 0.05
    a, g, l, net = eval_rule(rows, th, "le")
    if bestA is None or a > bestA[1]:
        bestA = (th, a, g, l, net)
print(f"best th={bestA[0]:.2f} acc={bestA[1]:.4f} (={bestA[1]*n:.0f}/{n}) "
      f"改对{bestA[2]} 改错{bestA[3]} 净{bestA[4]:+d}  Δ={bestA[1]-base_model:+.4f}")

print("\n=== Rule A 曲线 (含现部署 τ=0.40) ===")
for th in [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.60]:
    a, g, l, net = eval_rule(rows, th, "le")
    print(f"th={th:.2f} acc={a:.4f} 改对{g} 改错{l} 净{net:+d} Δ={a-base_model:+.4f}")

print("\n=== Rule B: margin>=th 退守票数 (你说的方向) ===")
bestB = None
for i in range(0, 19):
    th = i * 0.05
    a, g, l, net = eval_rule(rows, th, "ge")
    if bestB is None or a > bestB[1]:
        bestB = (th, a, g, l, net)
print(f"best th={bestB[0]:.2f} acc={bestB[1]:.4f} (={bestB[1]*n:.0f}/{n}) "
      f"改对{bestB[2]} 改错{bestB[3]} 净{bestB[4]:+d}  Δ={bestB[1]-base_model:+.4f}")

# 高置信段细节 (>=0.60)
hi = [r for r in rows if margin_of(r) >= 0.60]
if hi:
    m = sum(1 for r in hi if r["student_top_letter"] == r["gold_letter"]) / len(hi)
    v = sum(1 for r in hi if r["vote_top_letter"] == r["gold_letter"]) / len(hi)
    print(f"\n[margin>=0.60] n={len(hi)} model={m:.4f} votes={v:.4f}")
