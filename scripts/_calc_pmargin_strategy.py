#!/usr/bin/env python3
"""策略：模型 p_best margin < T 时跟票，否则用模型"""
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
        ranking = r.get("a4_ranking", [])
        if len(ranking) < 2: continue
        ps = sorted([x.get("p_best", 0) for x in ranking], reverse=True)
        p_margin = ps[0] - ps[1] if len(ps) >= 2 else ps[0]
        records.append({
            "gold": gold, "stu": stu_top, "vote": vote_top,
            "p_margin": p_margin, "disputed": r.get("disputed", False),
            "stu_ok": stu_top == gold, "vote_ok": vote_top == gold,
        })

print(f"总题数: {len(records)}")
print(f"学生准确率: {sum(r['stu_ok'] for r in records)/len(records):.4f}")
print(f"票数准确率: {sum(r['vote_ok'] for r in records)/len(records):.4f}")

# 按模型 p_margin 分桶
print("\n--- 按模型 p_best margin 分桶 ---")
print(f"{'p_margin':>10} {'total':>6} {'stu_acc':>8} {'vote_acc':>9}")
bins = [(0,0.05),(0.05,0.1),(0.1,0.15),(0.15,0.2),(0.2,0.3),(0.3,0.4),(0.4,0.5),(0.5,0.6),(0.6,0.8),(0.8,1.01)]
for lo, hi in bins:
    sub = [r for r in records if lo <= r["p_margin"] < hi]
    if not sub: continue
    sa = sum(r["stu_ok"] for r in sub)/len(sub)
    va = sum(r["vote_ok"] for r in sub)/len(sub)
    print(f"[{lo:.2f},{hi:.2f}) {len(sub):>6} {sa:>8.3f} {va:>9.3f}")

# 策略：p_margin < T 时跟票，否则用模型
print("\n--- 策略：模型 p_margin < T 时跟票，否则用模型 ---")
for T in [0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6, 0.7, 0.8]:
    correct = 0
    for r in records:
        if r["p_margin"] < T:
            correct += r["vote_ok"]
        else:
            correct += r["stu_ok"]
    print(f"  T={T:.2f}: acc={correct/len(records):.4f} ({correct}/{len(records)})")

# 策略2：disputed 时跟票
disputed_correct = sum(r["vote_ok"] if r["disputed"] else r["stu_ok"] for r in records)
print(f"\n--- disputed 时跟票: acc={disputed_correct/len(records):.4f} ---")
