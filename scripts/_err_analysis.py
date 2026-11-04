# -*- coding: utf-8 -*-
"""错误归因分析 v2: student_full_single 答错题目的分类 + 可提升点量化
1) 错误分类: 逆势改错(可修) / 跟票错(社区错) / 双错 / 平局段 / 零票段
2) 逆势行为按 vote margin 分桶
3) route_t=0.3 反事实: a4_ranking[0] 恢复路由前答案, 量化路由损益
4) p_best 置信度校准: 答对 vs 答错
"""
import json
from collections import defaultdict

BASE = "/root/autodl-tmp"
STU = f"{BASE}/ablation/student_full_single.jsonl"
TEA = f"{BASE}/teacher_val_trajectories.jsonl"
PAY = f"{BASE}/val_payloads.jsonl"


def load_stu(p):
    d = {}
    for line in open(p, encoding="utf-8"):
        r = json.loads(line)
        if r.get("status") == "ok" and r.get("student_top_letter"):
            d[int(r["QuestionId"])] = r
    return d


def load_tea(p):
    d = {}
    for line in open(p, encoding="utf-8"):
        r = json.loads(line)
        d[int(r["QuestionId"])] = r
    return d


def seg_of(votes):
    vs = list(votes.values())
    if not vs:
        return "none"
    mx = max(vs)
    if mx == 0:
        return "zero"
    return "tied" if sum(1 for v in vs if v == mx) > 1 else "top"


stu = load_stu(STU)
tea = load_tea(TEA)

cats = defaultdict(lambda: dict(n=0, tea_right=0, routed=0, dis=0, arity=0, ex=[]))
stats = dict(n=0, correct=0, vot_correct=0)

MB = [(0.0, 0.15), (0.15, 0.3), (0.3, 0.5), (0.5, 1.01)]
ovr = {i: dict(win=0, loss=0, n=0) for i in range(len(MB))}

# route 反事实
rt = dict(n=0, vtop_right=0, pre_right=0, gain=0, loss=0, ex_loss=[])
# p_best 校准
pb = dict(correct=[], wrong=[])
confident_wrong = 0
# 检索
ret = dict(correct=[], wrong=[])

for q, s in stu.items():
    gold = s["gold_letter"]
    st = s["student_top_letter"]
    vtop = s.get("vote_top_letter")
    votes = s.get("votes", {})
    seg = seg_of(votes)
    m = s.get("vote_margin")
    ok = (st == gold)
    stats["n"] += 1
    stats["correct"] += ok
    stats["vot_correct"] += (vtop == gold)

    ranking = s.get("a4_ranking") or []
    pre = ranking[0]["candidate"] if ranking and ranking[0].get("candidate") else None
    p1 = ranking[0].get("p_best") if ranking else None

    if isinstance(p1, (int, float)):
        pb["correct" if ok else "wrong"].append(p1)
        if not ok and p1 >= 0.7:
            confident_wrong += 1
    nr = s.get("n_retrieved_cases")
    if isinstance(nr, (int, float)):
        ret["correct" if ok else "wrong"].append(nr)

    # route 反事实
    if s.get("routed") and pre:
        rt["n"] += 1
        vr = (vtop == gold)
        pr = (pre == gold)
        rt["vtop_right"] += vr
        rt["pre_right"] += pr
        if vr and not pr:
            rt["gain"] += 1
        elif pr and not vr:
            rt["loss"] += 1
            if len(rt["ex_loss"]) < 5:
                rt["ex_loss"].append(q)

    # 逆势 win/loss(top 段)
    if seg == "top" and isinstance(m, (int, float)):
        mm = min(max(m, 0.0), 1.0)
        bi = next(i for i, (lo, hi) in enumerate(MB) if lo <= mm < hi)
        ovr[bi]["n"] += 1
        if st != vtop:
            if ok:
                ovr[bi]["win"] += 1
            elif vtop == gold:
                ovr[bi]["loss"] += 1

    if ok:
        continue

    if seg in ("zero", "none"):
        cat = "E_zero"
    elif seg == "tied":
        if st == vtop:
            cat = "E_tied_follow"
        elif gold == vtop:
            cat = "E_tied_override"
        else:
            cat = "E_tied_bothwrong"
    else:
        if st == vtop:
            cat = "E_follow_wrongvotes"
        elif gold == vtop:
            cat = "E_override_correctvotes"
        else:
            cat = "E_bothwrong"
    c = cats[cat]
    c["n"] += 1
    t = tea.get(q)
    if t and t.get("teacher_top_letter") == gold:
        c["tea_right"] += 1
    c["routed"] += bool(s.get("routed"))
    c["dis"] += bool(s.get("disputed"))
    c["arity"] += len(votes)
    if len(c["ex"]) < 4:
        c["ex"].append(q)

N = stats["n"]
ERR = N - stats["correct"]
print(f"n={N}  acc={stats['correct']/N:.4f}  votes_acc={stats['vot_correct']/N:.4f}  errors={ERR}")
print()
print(f"{'category':24s} {'n':>4s} {'%err':>6s} {'tea_right':>9s} {'routed':>6s} {'disputed':>8s} {'arity':>5s}")
ORDER = ["E_override_correctvotes", "E_follow_wrongvotes", "E_bothwrong",
         "E_tied_follow", "E_tied_override", "E_tied_bothwrong", "E_zero"]
for k in ORDER:
    c = cats.get(k)
    if not c:
        continue
    n = c["n"]
    print(f"{k:24s} {n:4d} {n/ERR:6.1%} {c['tea_right']:9d} {c['routed']:6d} "
          f"{c['dis']:8d} {c['arity']/max(n,1):5.1f}")

print()
print("top段 逆势行为按 vote margin 分桶 (win=逆势对, loss=逆势错):")
for i, (lo, hi) in enumerate(MB):
    b = ovr[i]
    print(f"  margin[{lo:.2f},{hi:.2f}): n={b['n']:4d}  win={b['win']:3d}  loss={b['loss']:3d}  "
          f"net={b['win']-b['loss']:+3d}")

print()
print(f"route_t=0.3 反事实 (n={rt['n']}): 路由后(vtop)对={rt['vtop_right']}  "
      f"路由前(A4原答)对={rt['pre_right']}  gain={rt['gain']} loss={rt['loss']}  "
      f"net={rt['gain']-rt['loss']:+d}")
print(f"  => 若关闭路由, 全量 acc 变化 = {rt['gain']-rt['loss']:+d}/{N} = "
      f"{(rt['gain']-rt['loss'])/N:+.4f}")
print(f"  路由改错示例: {rt['ex_loss']}")

print()
if pb["correct"] and pb["wrong"]:
    print(f"p_best(top1) 均值: 答对={sum(pb['correct'])/len(pb['correct']):.3f} "
          f"答错={sum(pb['wrong'])/len(pb['wrong']):.3f}  "
          f"高置信答错(p_best>=0.7)={confident_wrong}/{len(pb['wrong'])}")
if ret["correct"] and ret["wrong"]:
    print(f"检索案例数均值: 答对={sum(ret['correct'])/len(ret['correct']):.2f} "
          f"答错={sum(ret['wrong'])/len(ret['wrong']):.2f}")

print()
print("示例 qid:")
for k in ORDER:
    c = cats.get(k)
    if c:
        print(f"  {k}: {c['ex']}")

show = []
for k in ("E_override_correctvotes", "E_follow_wrongvotes"):
    show += [(k, q) for q in cats.get(k, {}).get("ex", [])[:3]]
if show:
    pay = {}
    want = {q for _, q in show}
    for line in open(PAY, encoding="utf-8"):
        r = json.loads(line)
        q = int(r["QuestionId"])
        if q in want:
            pay[q] = r
    print()
    print("=" * 70)
    for k, q in show:
        if q not in pay:
            continue
        s = stu[q]
        head = pay[q]["user"][:350].replace("\n", " | ")
        rk = s.get("a4_ranking") or []
        r0 = rk[0].get("reason", "") if rk else ""
        print(f"[{k}] Q{q}  votes={s.get('votes')}  gold={s['gold_letter']} "
              f"student={s['student_top_letter']}  vtop={s.get('vote_top_letter')}  "
              f"routed={s.get('routed')}")
        print(f"  A4理由: {r0[:150]}")
        print(f"  {head}")
        print("-" * 70)
