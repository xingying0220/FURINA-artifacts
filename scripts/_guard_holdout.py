# -*- coding: utf-8 -*-
"""tau=0.4 退守规则的 holdout 验证：val 随机对半切，A 半搜 tau，B 半验证"""
import json
import random
import pandas as pd

PARQUETS = ["/root/autodl-tmp/data/2024.parquet",
            "/root/autodl-tmp/data/2025.parquet",
            "/root/autodl-tmp/data/2026.parquet"]
RESULTS = "/root/autodl-tmp/student_t3ret_retrieval_val_results.jsonl"
PAYLOADS = "/root/autodl-tmp/val_payloads.jsonl"

score = {}
for pq in PARQUETS:
    df = pd.read_parquet(pq, columns=["Id", "Score"])
    for i, s in zip(df["Id"], df["Score"]):
        score[int(i)] = int(s)

def vote_top(cand_map):
    scored = sorted(cand_map.items(), key=lambda kv: (-score.get(int(kv[1]), 0), kv[0]))
    return scored[0][0]

payloads = {int(json.loads(l)["QuestionId"]): json.loads(l)
            for l in open(PAYLOADS, encoding="utf-8")}
recs = [json.loads(l) for l in open(RESULTS, encoding="utf-8")
        if json.loads(l).get("status") == "ok"]

items = []
for r in recs:
    qid = int(r["QuestionId"])
    p = payloads.get(qid)
    if not p:
        continue
    cmap = p["cand_map"]
    vt = vote_top(cmap)
    rank = sorted(r["a4_ranking"], key=lambda x: -x.get("p_best", 0.0))
    p1 = rank[0].get("p_best", 0.0)
    p2 = rank[1].get("p_best", 0.0) if len(rank) > 1 else 0.0
    items.append(dict(qid=qid, gold=r["gold_letter"], top1=r["student_top_letter"],
                      p1=p1, p2=p2, vt=vt))

rng = random.Random(123)
rng.shuffle(items)
A, B = items[:len(items)//2], items[len(items)//2:]

def guarded_sel(tau):
    def sel(x):
        if x["top1"] != x["vt"] and (x["p1"] - x["p2"]) < tau:
            return x["vt"]
        return x["top1"]
    return sel

def acc(data, sel):
    return sum(1 for x in data if sel(x) == x["gold"]) / len(data)

print(f"A(split)={len(A)}  B(holdout)={len(B)}")
print("\n[A 半：搜索] tau  overall")
best_tau, best = None, -1
for tau in (0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50):
    a = acc(A, guarded_sel(tau))
    print(f"   {tau:<5} {a:.4f}")
    if a > best:
        best, best_tau = a, tau
print(f"A 最优 tau={best_tau} ({best:.4f})")

print("\n[B 半：验证]")
print(f"   student原版   {acc(B, lambda x: x['top1']):.4f}")
print(f"   纯票数        {acc(B, lambda x: x['vt']):.4f}")
print(f"   退守(tau={best_tau}) {acc(B, guarded_sel(best_tau)):.4f}")
print(f"   退守(tau=0.4) {acc(B, guarded_sel(0.4)):.4f}")

# B 半按 tau=0.4 分段
sel = guarded_sel(0.4)
print("\n[B 半 tau=0.4 分段]（票数模式）")
def seg(x, payloads=payloads, score=score):
    p = payloads[x["qid"]]
    votes = {L: score.get(int(a), 0) for L, a in p["cand_map"].items()}
    mx = max(votes.values())
    if all(v <= 0 for v in votes.values()):
        return "zero"
    if sum(1 for v in votes.values() if v == mx) > 1:
        return "tied"
    return "uniquetop"
for s in ("zero", "tied", "uniquetop"):
    g = [x for x in B if seg(x) == s]
    c = sum(1 for x in g if sel(x) == x["gold"])
    v = sum(1 for x in g if x["vt"] == x["gold"])
    st = sum(1 for x in g if x["top1"] == x["gold"])
    print(f"   {s:9s} guard={c/len(g):.4f}  stu={st/len(g):.4f}  vote={v/len(g):.4f}  n={len(g)}")
