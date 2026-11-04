# -*- coding: utf-8 -*-
"""弱信号段(零票/同票)提升空间分析:
1) SC5 vs single greedy 分段对比 -> 若 SC5 弱段更强, 零成本拼混合策略
2) 同票段学生 vs 老师差距(机制: 位置偏差) -> 学生选择/票数top 的位置分布
"""
import json
from collections import defaultdict

FULL = "/root/autodl-tmp/ablation/student_full_single.jsonl"
SC5 = "/root/autodl-tmp/student_combo_dev_results.jsonl"
TEA = "/root/autodl-tmp/teacher_val_trajectories.jsonl"


def load(p, tea=False):
    d = {}
    for line in open(p, encoding="utf-8"):
        r = json.loads(line)
        if not tea and not (r.get("status") == "ok" and r.get("student_top_letter")):
            continue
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


full = load(FULL)
sc5 = load(SC5)
tea = load(TEA, tea=True)
qids = sorted(set(full) & set(sc5) & set(tea))

# ---- 1) SC5 vs single 分段 + 混合策略 ----
agg = defaultdict(lambda: dict(n=0, f=0, s=0, t=0, mix=0))
for q in qids:
    a, b = full[q], sc5[q]
    seg = seg_of(a.get("votes", {}))
    cf = a["student_top_letter"] == a["gold_letter"]
    cs = b["student_top_letter"] == b["gold_letter"]
    ct = tea[q]["teacher_top_letter"] == a["gold_letter"]
    for key in (seg, "ALL"):
        c = agg[key]
        c["n"] += 1
        c["f"] += cf
        c["s"] += cs
        c["t"] += ct
        # 混合: 弱段用 SC5, 强段用 single
        c["mix"] += (cs if seg in ("zero", "tied") else cf)

print("=== 1) SC5 vs single vs teacher 分段 (n=%d) ===" % len(qids))
print(f"{'seg':5s} {'n':>4s} {'single':>7s} {'SC5':>7s} {'teacher':>8s} {'混合(SC5弱+single强)':>10s}")
for seg in ("zero", "tied", "top", "ALL"):
    c = agg[seg]
    n = max(c["n"], 1)
    print(f"{seg:5s} {c['n']:4d} {c['f']/n:7.4f} {c['s']/n:7.4f} {c['t']/n:8.4f} {c['mix']/n:12.4f}")

# ---- 2) 同票段位置偏差: 学生/票数top 的选择分布 ----
print("\n=== 2) 同票段位置偏差 ===")
pos_s = defaultdict(int)
pos_v = defaultdict(int)
pos_t = defaultdict(int)
n_tied = 0
tie_first_right = 0
tie_first_n = 0
for q in qids:
    a = full[q]
    if seg_of(a.get("votes", {})) != "tied":
        continue
    n_tied += 1
    keys = list(a["votes"].keys())  # 候选顺序
    first = keys[0] if keys else None
    st = a["student_top_letter"]
    vt = a.get("vote_top_letter")
    tt = tea[q]["teacher_top_letter"]
    pos_s[st] += 1
    pos_v[vt] += 1
    pos_t[tt] += 1
    tie_first_n += 1
    tie_first_right += (st == first)

print(f"tied n={n_tied}")
print(f"学生选择分布: {dict(sorted(pos_s.items(), key=str))}")
print(f"票数top分布:  {dict(sorted(pos_v.items(), key=str))}  <- 若偏A/首候选即位置偏差")
print(f"老师选择分布: {dict(sorted(pos_t.items(), key=str))}")
print(f"学生选首候选比例: {tie_first_right}/{tie_first_n} = {tie_first_right/max(tie_first_n,1):.4f}")

# ---- 3) 同票段: 学生跟票错 vs 老师在这些题上的表现 ----
print("\n=== 3) 同票段学生跟票(vote_top)时的双方表现 ===")
fol_n = fol_s = fol_t = 0
ovr_n = ovr_s = ovr_t = 0
for q in qids:
    a = full[q]
    if seg_of(a.get("votes", {})) != "tied":
        continue
    gold = a["gold_letter"]
    st, vt = a["student_top_letter"], a.get("vote_top_letter")
    tt = tea[q]["teacher_top_letter"]
    if st == vt:
        fol_n += 1
        fol_s += (st == gold)
        fol_t += (tt == gold)
    else:
        ovr_n += 1
        ovr_s += (st == gold)
        ovr_t += (tt == gold)
print(f"学生跟票top: n={fol_n}  学生={fol_s/max(fol_n,1):.4f}  老师={fol_t/max(fol_n,1):.4f}")
print(f"学生逆势:    n={ovr_n}  学生={ovr_s/max(ovr_n,1):.4f}  老师={ovr_t/max(ovr_n,1):.4f}")
