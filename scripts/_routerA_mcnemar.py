# -*- coding: utf-8 -*-
"""路由A(零票/同票->学生, 唯一最高票->票数) vs 票数/学生/guard(t=0.40) 的 val McNemar 精确检验"""
import json, math
from math import comb
import pandas as pd

PARQUETS = ["/root/autodl-tmp/data/2024.parquet",
            "/root/autodl-tmp/data/2025.parquet",
            "/root/autodl-tmp/data/2026.parquet"]
RESULTS = "/root/autodl-tmp/student_t3ret_retrieval_val_results.jsonl"
PAYLOADS = "/root/autodl-tmp/val_payloads.jsonl"
TAU = 0.40

score = {}
for pq in PARQUETS:
    dfp = pd.read_parquet(pq, columns=["Id", "Score"])
    for i, s in zip(dfp["Id"], dfp["Score"]):
        score[int(i)] = int(s)

def vote_top(cand_map):
    return sorted(cand_map.items(), key=lambda kv: (-score.get(int(kv[1]), 0), kv[0]))[0][0]

payloads = {int(json.loads(l)["QuestionId"]): json.loads(l)
            for l in open(PAYLOADS, encoding="utf-8")}

rows = []
for line in open(RESULTS, encoding="utf-8"):
    r = json.loads(line)
    if r.get("status") != "ok":
        continue
    qid = int(r["QuestionId"])
    p = payloads.get(qid)
    if not p:
        continue
    vt = vote_top(p["cand_map"])
    rank = sorted(r["a4_ranking"], key=lambda x: -x.get("p_best", 0.0))
    p1 = rank[0].get("p_best", 0.0)
    p2 = rank[1].get("p_best", 0.0) if len(rank) > 1 else 0.0
    top1, gold = r["student_top_letter"], r["gold_letter"]
    guard_sel = vt if (top1 != vt and (p1 - p2) < TAU) else top1
    nc = len(p["cand_map"])
    sv = score.get(int(p["cand_map"].get(vt, -1)), 0)
    if sv == 0:
        seg = "zero+gold"
    elif nc == 1:
        seg = "single"
    elif all(score.get(int(a), 0) == sv for k, a in p["cand_map"].items() if k != vt):
        seg = "tied-top"
    else:
        seg = "unique-top"
    router_sel = top1 if seg in ("zero+gold", "tied-top", "single") else vt
    rows.append(dict(qid=qid, seg=seg, stu=(top1 == gold), vot=(vt == gold),
                     grd=(guard_sel == gold), rtr=(router_sel == gold)))

n = len(rows)
def acc(k):
    return sum(r[k] for r in rows) / n

def wilson(k, nn, z=1.959964):
    ph = k / nn
    d = 1 + z * z / nn
    c = (ph + z * z / (2 * nn)) / d
    h = z * math.sqrt(ph * (1 - ph) / nn + z * z / (4 * nn * nn)) / d
    return c - h, c + h

def mcnemar(name, ka, kb):
    a_win = sum(r[ka] and (not r[kb]) for r in rows)
    b_win = sum((not r[ka]) and r[kb] for r in rows)
    nn = a_win + b_win
    if nn == 0:
        p = 1.0
    else:
        k = min(a_win, b_win)
        p = min(1.0, 2 * sum(comb(nn, i) for i in range(k + 1)) / 2 ** nn)
    print(f"{name:26s} {acc(ka):.4f} vs {acc(kb):.4f}  diff={acc(ka)-acc(kb):+.4f}  "
          f"{ka}_win/{kb}_win={a_win}/{b_win}  exact_p={p:.4f}")

print(f"N={n}")
for key in ("rtr", "grd", "vot", "stu"):
    k = sum(r[key] for r in rows)
    lo, hi = wilson(k, n)
    print(f"  {key}: {k}/{n} = {k/n:.4f}  Wilson[{lo:.4f},{hi:.4f}]")
print()
print("== McNemar (exact, two-sided) ==")
mcnemar("routerA > votes", "rtr", "vot")
mcnemar("routerA > student", "rtr", "stu")
mcnemar("routerA > guard(t=.40)", "rtr", "grd")
mcnemar("guard(t=.40) > votes", "grd", "vot")
mcnemar("student > votes", "stu", "vot")
print()
print("== routerA by segment ==")
for seg in ("tied-top", "unique-top", "zero+gold", "single"):
    d = [r for r in rows if r["seg"] == seg]
    if not d:
        continue
    m = len(d)
    print(f"  {seg:11s} n={m:4d}  rtr={sum(r['rtr'] for r in d)/m:.4f}  "
          f"vot={sum(r['vot'] for r in d)/m:.4f}  stu={sum(r['stu'] for r in d)/m:.4f}  "
          f"grd={sum(r['grd'] for r in d)/m:.4f}")
