#!/usr/bin/env python3
"""四段路由: 平票桶(v<lo)信学生 | 高票(v>=hi)跟票 | 中间看p_margin"""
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

recs = []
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
        recs.append({"qid": qid, "gold": gold, "stu": stu_top, "vote": vote_top,
                     "v_margin": v_margin, "p_margin": p_margin,
                     "stu_ok": stu_top == gold, "vote_ok": vote_top == gold})

N = len(recs)

# 平票桶精确统计
flat = [r for r in recs if r["v_margin"] < 0.1]
print(f"平票桶 v<0.1: n={len(flat)} stu={sum(r['stu_ok'] for r in flat)} ({sum(r['stu_ok'] for r in flat)/len(flat):.3f}) vote={sum(r['vote_ok'] for r in flat)} ({sum(r['vote_ok'] for r in flat)/len(flat):.3f})")
flat0 = [r for r in recs if r["v_margin"] == 0.0]
print(f"完全平票 v=0: n={len(flat0)} stu={sum(r['stu_ok'] for r in flat0)} ({sum(r['stu_ok'] for r in flat0)/len(flat0):.3f}) vote={sum(r['vote_ok'] for r in flat0)} ({sum(r['vote_ok'] for r in flat0)/len(flat0):.3f})")

# 四段路由网格: v<lo 学生 | v>=hi 票 | 中间 p>=pth 学生 else 票
print("\n--- 四段路由网格 ---")
results = []
for lo in [0.05, 0.1, 0.15]:
    for hi in [0.3, 0.4]:
        for pth in [0.4, 0.5]:
            correct = 0
            for r in recs:
                if r["v_margin"] < lo:
                    correct += r["stu_ok"]
                elif r["v_margin"] >= hi:
                    correct += r["vote_ok"]
                elif r["p_margin"] >= pth:
                    correct += r["stu_ok"]
                else:
                    correct += r["vote_ok"]
            results.append((correct/N, lo, hi, pth, correct))
for acc, lo, hi, pth, correct in sorted(results, reverse=True)[:10]:
    print(f"  v<{lo}:模 | v>={hi}:票 | mid p>={pth}:模 | else:票 => {correct}/{N} = {acc:.4f}")

# 变体: 中间桶 else 也用学生
print("\n--- 四段变体(mid else 用学生) ---")
for lo in [0.05, 0.1, 0.15]:
    for hi in [0.3, 0.4]:
        for pth in [0.4, 0.5]:
            correct = 0
            for r in recs:
                if r["v_margin"] < lo or (lo <= r["v_margin"] < hi and r["p_margin"] >= pth):
                    correct += r["stu_ok"]
                else:
                    correct += r["vote_ok"]
            print(f"  v<{lo}:模 | v>={hi}:票 | mid p>={pth}:模 | else:模 => {correct}/{N} = {correct/N:.4f}")
