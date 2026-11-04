# -*- coding: utf-8 -*-
"""路由策略的干净 B 半验证:
1) val 对半 (seed 123 shuffle)
2) A 半上逐段推导策略: 每段在 {stu, vot, grd(t=0.40)} 里选 acc 最高者, 平票时按 vot>grd>stu 取简
3) 策略冻结后应用到 B 半, 报 B 半 acc + Wilson + 对 votes/student/guard 的 McNemar 精确检验
"""
import json, math, random
from math import comb
import pandas as pd

PARQUETS = ["/root/autodl-tmp/data/2024.parquet",
            "/root/autodl-tmp/data/2025.parquet",
            "/root/autodl-tmp/data/2026.parquet"]
RESULTS = "/root/autodl-tmp/student_t3ret_retrieval_val_results.jsonl"
PAYLOADS = "/root/autodl-tmp/val_payloads.jsonl"
TAU = 0.40
SEED = 123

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
    grd_sel = vt if (top1 != vt and (p1 - p2) < TAU) else top1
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
    rows.append(dict(qid=qid, seg=seg, stu=(top1 == gold), vot=(vt == gold),
                     grd=(grd_sel == gold)))

n = len(rows)
idx = list(range(n))
random.Random(SEED).shuffle(idx)
A = set(idx[:n // 2])
B = set(idx[n // 2:])

SEGS = ["tied-top", "unique-top", "zero+gold", "single"]
ORDER = ["vot", "grd", "stu"]   # tie-break: 越简单越优先 (不依赖模型者优先)

def half_acc(seg, key, half):
    d = [r for i, r in enumerate(rows) if r["seg"] == seg and i in half]
    return (len(d), sum(r[key] for r in d) / len(d)) if d else (0, 0.0)

print(f"N={n}  A={len(A)}  B={len(B)}  seed={SEED}")
print()
print("== step 1: A-half per-segment accs -> derive policy ==")
policy = {}
for seg in SEGS:
    accs = {}
    for m in ORDER:
        cnt, a = half_acc(seg, m, A)
        accs[m] = (cnt, a)
    best = max(ORDER, key=lambda m: accs[m][1])
    policy[seg] = best
    parts = "  ".join(f"{m}={accs[m][1]:.4f}(n={accs[m][0]})" for m in ("stu", "vot", "grd"))
    print(f"  {seg:11s} {parts}  -> policy: {best}")
print(f"  policy = {policy}")

def wilson(k, nn, z=1.959964):
    ph = k / nn
    d = 1 + z * z / nn
    c = (ph + z * z / (2 * nn)) / d
    h = z * math.sqrt(ph * (1 - ph) / nn + z * z / (4 * nn * nn)) / d
    return c - h, c + h

def mcnemar(name, pairs):
    a_win = sum(r[ka] and (not r[kb]) for ka, kb, r in pairs)
    b_win = sum((not r[ka]) and r[kb] for ka, kb, r in pairs)
    nn = a_win + b_win
    if nn == 0:
        p = 1.0
    else:
        k = min(a_win, b_win)
        p = min(1.0, 2 * sum(comb(nn, i) for i in range(k + 1)) / 2 ** nn)
    na = sum(r[ka] for ka, kb, r in pairs) / len(pairs)
    nb = sum(r[kb] for ka, kb, r in pairs) / len(pairs)
    print(f"{name:26s} {na:.4f} vs {nb:.4f}  diff={na-nb:+.4f}  "
          f"win/lose={a_win}/{b_win}  exact_p={p:.4f}")

Brows = [(i, r) for i, r in enumerate(rows) if i in B]
# 应用冻结策略
for i, r in Brows:
    r["rtr"] = r[policy.get(r["seg"], "vot")]

kB = sum(r["rtr"] for _, r in Brows)
lo, hi = wilson(kB, len(Brows))
print()
print("== step 2: B-half results (policy frozen from A) ==")
print(f"  router(B-half): {kB}/{len(Brows)} = {kB/len(Brows):.4f}  Wilson[{lo:.4f},{hi:.4f}]")
for m in ("stu", "vot", "grd"):
    k = sum(r[m] for _, r in Brows)
    print(f"  {m:5s}(B-half): {k}/{len(Brows)} = {k/len(Brows):.4f}")
print()
print("== B-half McNemar (exact, two-sided) ==")
for m in ("vot", "stu", "grd"):
    pr = [("rtr", m, r) for _, r in Brows]
    mcnemar(f"router > {m}", pr)
print()
print("== B-half router by segment ==")
for seg in SEGS:
    d = [r for _, r in Brows if r["seg"] == seg]
    if not d:
        continue
    m = len(d)
    print(f"  {seg:11s} n={m:4d}  rtr={sum(r['rtr'] for r in d)/m:.4f}  "
          f"vot={sum(r['vot'] for r in d)/m:.4f}  stu={sum(r['stu'] for r in d)/m:.4f}  "
          f"grd={sum(r['grd'] for r in d)/m:.4f}")
