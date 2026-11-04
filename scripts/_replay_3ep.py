# -*- coding: utf-8 -*-
"""3ep 新模型零成本重放调优: guard tau / route_t / 组合 / 分段 / SC置信
数据源: /root/autodl-tmp/ablation/student_full_single.jsonl (单次贪心 0.7115)
        /root/autodl-tmp/student_combo_dev_results.jsonl (SC=5 0.7099)
"""
import json

SINGLE = "/root/autodl-tmp/ablation/student_full_single.jsonl"
SC5 = "/root/autodl-tmp/student_combo_dev_results.jsonl"


def load(path):
    rows = []
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        if r.get("status") != "ok":
            continue
        rank = sorted(r["a4_ranking"], key=lambda x: -x.get("p_best", 0.0))
        r["_a4_top"] = rank[0]["candidate"]
        r["_p1"] = rank[0].get("p_best", 0.0)
        r["_p2"] = rank[1].get("p_best", 0.0) if len(rank) > 1 else 0.0
        r["_margin"] = r["_p1"] - r["_p2"]
        rows.append(r)
    return rows


def acc(rows, pick):
    return sum(1 for r in rows if pick(r) == r["gold_letter"]) / len(rows)


def guard_pick(r, tau):
    top1, vt = r["student_top_letter"], r["vote_top_letter"]
    if top1 == vt:
        return top1
    return vt if r["_margin"] < tau else top1


def route_pick(r, t):
    # vote_margin >= t 强制跟票; 否则 A4 自由输出(含中间带先验影响, 近似)
    return r["vote_top_letter"] if r["vote_margin"] >= t else r["_a4_top"]


def combo_pick(r, t, tau):
    # 先 route_t 强制跟票; 未被路由的题再按 guard 判
    if r["vote_margin"] >= t:
        return r["vote_top_letter"]
    return guard_pick(r, tau)


def seg_of(r):
    vs = list(r["votes"].values())
    if max(vs) == 0:
        return "zero"
    return "tied" if sum(1 for v in vs if v == max(vs)) > 1 else "top"


def report(name, rows, pick):
    a = acc(rows, pick)
    print(f"{name}: acc={a:.4f} (n={len(rows)})")
    return a


rows = load(SINGLE)
n = len(rows)
print(f"=== full_single n={n} ===")
report("baseline(student)", rows, lambda r: r["student_top_letter"])
report("votes", rows, lambda r: r["vote_top_letter"])
report("oracle(student/votes)", rows,
       lambda r: r["student_top_letter"] if r["student_top_letter"] == r["gold_letter"] else r["vote_top_letter"])

print("\n--- guard tau grid ---")
best_tau, best_a = None, 0.0
for tau in [x / 100 for x in range(5, 96, 5)]:
    a = acc(rows, lambda r: guard_pick(r, tau))
    mark = ""
    if a > best_a:
        best_a, best_tau = a, tau
        mark = " *"
    print(f"tau={tau:.2f}: {a:.4f}{mark}")
print(f"BEST guard: tau={best_tau} acc={best_a:.4f}")

print("\n--- route_t grid (final = vt if vote_margin>=t else a4_top) ---")
best_t, best_ar = None, 0.0
for t in [0.0, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 1.01]:
    a = acc(rows, lambda r: route_pick(r, t))
    mark = ""
    if a > best_ar:
        best_ar, best_t = a, t
        mark = " *"
    print(f"t={t:.2f}: {a:.4f}{mark}")
print(f"BEST route: t={best_t} acc={best_ar:.4f}")

print("\n--- combo route_t + guard tau ---")
best = (0.0, None, None)
for t in [0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 1.01]:
    line = []
    for tau in [0.0, 0.2, 0.3, 0.4, 0.5, 0.6]:
        a = acc(rows, lambda r: combo_pick(r, t, tau))
        line.append(f"{a:.4f}")
        if a > best[0]:
            best = (a, t, tau)
    print(f"t={t:.2f}: " + " ".join(line))
print(f"BEST combo: acc={best[0]:.4f} at t={best[1]} tau={best[2]}")

print("\n--- segments (baseline / best-guard) ---")
for s in ["zero", "tied", "top"]:
    sub = [r for r in rows if seg_of(r) == s]
    if not sub:
        continue
    a0 = acc(sub, lambda r: r["student_top_letter"])
    av = acc(sub, lambda r: r["vote_top_letter"])
    ag = acc(sub, lambda r: guard_pick(r, best_tau))
    print(f"{s}: n={len(sub)} student={a0:.4f} votes={av:.4f} guard={ag:.4f}")

# SC=5 置信 guard
try:
    rows5 = load(SC5)
    print(f"\n=== combo SC5 n={len(rows5)} ===")
    report("baseline(sc5)", rows5, lambda r: r["student_top_letter"])
    cnt = [r for r in rows5 if r.get("sc_top1_count") is not None]
    if cnt:
        print("--- sc_count guard: sc_top1_count<=k -> votes ---")
        for k in [1, 2, 3, 4]:
            def p5(r, k=k):
                top1, vt = r["student_top_letter"], r["vote_top_letter"]
                if top1 == vt:
                    return top1
                return vt if (r.get("sc_top1_count") or 5) <= k else top1
            print(f"k={k}: {acc(rows5, p5):.4f}")
except FileNotFoundError:
    print("\n(SC5 file not found, skip)")
