#!/usr/bin/env python3
"""在 TRAIN 集上独立复验三条规则的方向性（科学性检验）
R-VOTE: margin>=0.3 时票top acc 是否显著高于教师/其他
R-ZERO: 票0候选是gold的比率(控制曝光混杂: 按答案年龄/排名分层困难,先看总体)
R-ROUTE: 路由阈值在train上的最优区间是否与val一致
"""
import json
import pandas as pd
import pyarrow.parquet as pq

# train payloads
train_payloads = "/root/autodl-tmp/teacher_payloads.jsonl"
PARTS = ["/root/autodl-tmp/data/2024.parquet", "/root/autodl-tmp/data/2025.parquet", "/root/autodl-tmp/data/2026.parquet"]

id2score = {}
for p in PARTS:
    t = pq.read_table(p, columns=["Id", "Score"])
    for i, s in zip(t.column("Id").to_pylist(), t.column("Score").to_pylist()):
        id2score[i] = s

# 检查 payload 字段
with open(train_payloads) as f:
    first = json.loads(f.readline())
print("payload keys:", sorted(first.keys()))
has_gold = "gold_letter" in first
print("has gold_letter:", has_gold)

if not has_gold:
    print("无 gold, 退出")
    raise SystemExit

recs = []
with open(train_payloads) as f:
    for line in f:
        r = json.loads(line)
        gold = r.get("gold_letter")
        cand_map = r.get("cand_map", {})
        if not gold or not cand_map: continue
        vote_scores = {c: id2score.get(aid, 0) for c, aid in cand_map.items()}
        if not vote_scores: continue
        sv = sorted(vote_scores.values(), reverse=True)
        v_margin = (sv[0] - sv[1]) / max(sum(sv), 1) if len(sv) >= 2 else 1.0
        vote_top = max(vote_scores, key=vote_scores.get)
        n_cands = len(vote_scores)
        total_votes = sum(vote_scores.values())
        recs.append({"gold": gold, "vote_top": vote_top, "v_margin": v_margin,
                     "vote_scores": vote_scores, "n_cands": n_cands,
                     "total_votes": total_votes,
                     "vote_ok": vote_top == gold,
                     "gold_votes": vote_scores.get(gold, 0),
                     "gold_is_top": vote_top == gold})

N = len(recs)
print(f"\nTRAIN 集: {N} 题")

# R-VOTE: 票top acc 按 margin 分桶 (train)
print("\n--- R-VOTE: 票数准确率按 v_margin 分桶 (train) ---")
bins = [(0,0.05),(0.05,0.1),(0.1,0.15),(0.15,0.2),(0.2,0.3),(0.3,0.4),(0.4,0.5),(0.5,1.01)]
for lo, hi in bins:
    sub = [r for r in recs if lo <= r["v_margin"] < hi]
    if not sub: continue
    va = sum(r["vote_ok"] for r in sub)/len(sub)
    print(f"  [{lo:.2f},{hi:.2f}) n={len(sub):>5} vote_acc={va:.3f}")

# R-ZERO: 票0候选是gold的比率 (train, 按候选级别统计)
n_gold0 = sum(1 for r in recs if r["gold_votes"] == 0)
print(f"\n--- R-ZERO: gold 票数为 0 的题 ---")
print(f"  gold票0: {n_gold0}/{N} ({n_gold0/N:.3f})")
# 候选级别: 票0候选是gold的条件概率
cand0 = 0; cand0_gold = 0; candp = 0; candp_gold = 0
for r in recs:
    for c, s in r["vote_scores"].items():
        if s == 0:
            cand0 += 1
            if c == r["gold"]: cand0_gold += 1
        else:
            candp += 1
            if c == r["gold"]: candp_gold += 1
print(f"  候选级: 票0候选 {cand0} 个, 其中是gold {cand0_gold} ({cand0_gold/max(cand0,1):.4f})")
print(f"  候选级: 票>0候选 {candp} 个, 其中是gold {candp_gold} ({candp_gold/max(candp,1):.4f})")
print(f"  似然比: {(cand0_gold/max(cand0,1))/(candp_gold/max(candp,1)):.3f}")

# 曝光混杂检验: 票0候选多出现在多候选题?
avg_cands_0 = sum(r["n_cands"] for r in recs if r["vote_scores"].get(r["gold"],0)==0)/max(n_gold0,1)
avg_cands_p = sum(r["n_cands"] for r in recs if r["vote_scores"].get(r["gold"],0)>0)/max(N-n_gold0,1)
print(f"  混杂检查: gold票0题的平均候选数={avg_cands_0:.2f}, gold票>0题={avg_cands_p:.2f}")

# R-ROUTE: train 上三段路由最优阈值(无学生, 用 票/教师无 => 只能看票acc的分布一致性)
print("\n--- R-ROUTE: train 上 margin>=0.3 的票acc vs <0.15 的票acc ---")
hi = [r for r in recs if r["v_margin"] >= 0.3]
lo = [r for r in recs if r["v_margin"] < 0.15]
print(f"  margin>=0.3: n={len(hi)} vote_acc={sum(r['vote_ok'] for r in hi)/len(hi):.3f}")
print(f"  margin<0.15: n={len(lo)} vote_acc={sum(r['vote_ok'] for r in lo)/len(lo):.3f}")
