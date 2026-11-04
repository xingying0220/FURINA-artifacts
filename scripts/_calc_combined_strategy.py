#!/usr/bin/env python3
"""组合策略：票数margin + 模型p_margin 双重路由"""
import json
import pyarrow.parquet as pq

STU_FILE = "/root/autodl-tmp/student_t3ret_retrieval_val_results.jsonl"
VAL_FILE = "/root/autodl-tmp/val_payloads.jsonl"
PARTS = ["/root/autodl-tmp/data/2024.parquet", "/root/autodl-tmp/data/2025.parquet", "/root/autodl-tmp/data/2026.parquet"]

id2score = {}
for p in PARTS:
    t = pq.read_table(p, columns=["Id", "Score"])
    for i, s in zip(t.column("Id").to_pylist(), t.column("Score").to_pylist()):
        id2score[i] = s

val = {}
with open(VAL_FILE) as f:
    for line in f:
        r = json.loads(line)
        val[r["QuestionId"]] = r

records = []
with open(STU_FILE) as f:
    for line in f:
        r = json.loads(line)
        qid = r["QuestionId"]
        v = val.get(qid)
        if not v: continue
        gold = r.get("gold_letter")
        stu_top = r.get("student_top_letter")
        if not gold or not stu_top: continue
        cand_map = v.get("cand_map", {})
        vote_scores = {letter: id2score.get(aid, 0) for letter, aid in cand_map.items()}
        if not vote_scores: continue
        vote_top = max(vote_scores, key=vote_scores.get)
        sv = sorted(vote_scores.values(), reverse=True)
        v_margin = (sv[0] - sv[1]) / max(sum(sv), 1) if len(sv) >= 2 else 1.0
        ranking = r.get("a4_ranking", [])
        if len(ranking) < 2: continue
        ps = sorted([x.get("p_best", 0) for x in ranking], reverse=True)
        p_margin = ps[0] - ps[1] if len(ps) >= 2 else ps[0]
        records.append({
            "gold": gold, "stu": stu_top, "vote": vote_top,
            "v_margin": v_margin, "p_margin": p_margin,
            "stu_ok": stu_top == gold, "vote_ok": vote_top == gold,
        })

N = len(records)
print(f"总题数: {N}")

# 四象限：票数margin高/低 x 模型p_margin高/低
print("\n--- 四象限分析 ---")
print(f"{'v_margin':>10} {'p_margin':>10} {'total':>6} {'stu_acc':>8} {'vote_acc':>9} {'best':>6}")
combos = [
    ("high", "high", lambda r: r["v_margin"]>=0.4 and r["p_margin"]>=0.4),
    ("high", "low",  lambda r: r["v_margin"]>=0.4 and r["p_margin"]<0.4),
    ("low",  "high", lambda r: r["v_margin"]<0.4 and r["p_margin"]>=0.4),
    ("low",  "low",  lambda r: r["v_margin"]<0.4 and r["p_margin"]<0.4),
]
for vlabel, plabel, cond in combos:
    sub = [r for r in records if cond(r)]
    if not sub: continue
    sa = sum(r["stu_ok"] for r in sub)/len(sub)
    va = sum(r["vote_ok"] for r in sub)/len(sub)
    best = "stu" if sa > va else "vote"
    print(f"{vlabel:>10} {plabel:>10} {len(sub):>6} {sa:>8.3f} {va:>9.3f} {best:>6}")

# 组合策略1: v_margin>=0.4跟票; 否则p_margin>=0.4用模型; 否则跟票
def strat1(r):
    if r["v_margin"] >= 0.4:
        return r["vote_ok"]
    elif r["p_margin"] >= 0.4:
        return r["stu_ok"]
    else:
        return r["vote_ok"]

# 组合策略2: v_margin>=0.4跟票; 否则p_margin>=0.4用模型; 否则选学生和票数中p_margin更高的... 实际就跟票
# 组合策略3: v_margin>=0.4跟票; 否则p_margin>=0.5用模型; 否则跟票
def strat3(r):
    if r["v_margin"] >= 0.4:
        return r["vote_ok"]
    elif r["p_margin"] >= 0.5:
        return r["stu_ok"]
    else:
        return r["vote_ok"]

# 组合策略4: 总是选 票数margin高时跟票，否则模型p_margin高时用模型，否则跟票
# 但加一个：当学生和票数一致时，直接采信
def strat4(r):
    if r["stu"] == r["vote"]:
        return r["stu_ok"]  # 两者一致
    if r["v_margin"] >= 0.4:
        return r["vote_ok"]
    elif r["p_margin"] >= 0.4:
        return r["stu_ok"]
    else:
        return r["vote_ok"]

print("\n--- 组合策略准确率 ---")
for name, fn in [("v>=0.4票|p>=0.4模|else票", strat1),
                  ("v>=0.4票|p>=0.5模|else票", strat3),
                  ("一致则信|v>=0.4票|p>=0.4模|else票", strat4)]:
    correct = sum(fn(r) for r in records)
    print(f"  {name}: acc={correct/N:.4f} ({correct}/{N})")

# 理论上限：每格选最优
oracle = 0
for vlabel, plabel, cond in combos:
    sub = [r for r in records if cond(r)]
    sa = sum(r["stu_ok"] for r in sub)
    va = sum(r["vote_ok"] for r in sub)
    oracle += max(sa, va)
print(f"\n理论上限（每格选最优）: acc={oracle/N:.4f} ({oracle}/{N})")
