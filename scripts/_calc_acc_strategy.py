#!/usr/bin/env python3
"""计算当前准确率 + margin<0.4跟票策略的理论准确率"""
import json, re
import pyarrow.parquet as pq

STU_FILE = "/root/autodl-tmp/student_t3ret_retrieval_val_results.jsonl"
VAL_FILE = "/root/autodl-tmp/val_payloads.jsonl"
PARTS = ["/root/autodl-tmp/data/2024.parquet", "/root/autodl-tmp/data/2025.parquet", "/root/autodl-tmp/data/2026.parquet"]

# 票数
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

# 学生结果
total = 0
stu_correct = 0
vote_correct = 0
both_correct = 0
margin_bins = {}  # margin -> {total, stu_correct, vote_correct}

with open(STU_FILE) as f:
    for line in f:
        r = json.loads(line)
        qid = r["QuestionId"]
        v = val.get(qid)
        if not v:
            continue
        gold = r.get("gold_letter")
        stu_top = r.get("student_top_letter")
        if not gold or not stu_top:
            continue
        cand_map = v.get("cand_map", {})
        vote_scores = {letter: id2score.get(aid, 0) for letter, aid in cand_map.items()}
        if not vote_scores:
            continue
        vote_top = max(vote_scores, key=vote_scores.get)
        sv = sorted(vote_scores.values(), reverse=True)
        margin = (sv[0] - sv[1]) / max(sum(sv), 1) if len(sv) >= 2 else 1.0

        total += 1
        s_ok = (stu_top == gold)
        v_ok = (vote_top == gold)
        if s_ok: stu_correct += 1
        if v_ok: vote_correct += 1
        if s_ok and v_ok: both_correct += 1

        # 分桶
        b = round(margin, 1)
        if b not in margin_bins:
            margin_bins[b] = {"total": 0, "stu": 0, "vote": 0}
        margin_bins[b]["total"] += 1
        if s_ok: margin_bins[b]["stu"] += 1
        if v_ok: margin_bins[b]["vote"] += 1

print(f"总题数: {total}")
print(f"学生准确率: {stu_correct/total:.4f} ({stu_correct}/{total})")
print(f"票数准确率: {vote_correct/total:.4f} ({vote_correct}/{total})")
print(f"两者都对: {both_correct}")

# margin 分桶
print("\n--- 按 vote margin 分桶 ---")
print(f"{'margin':>8} {'total':>6} {'stu_acc':>8} {'vote_acc':>9}")
for b in sorted(margin_bins.keys()):
    d = margin_bins[b]
    print(f"{b:>8.1f} {d['total']:>6} {d['stu']/d['total']:>8.3f} {d['vote']/d['total']:>9.3f}")

# 策略：margin < threshold 时跟票，否则用学生
print("\n--- 策略：margin < T 时跟票，否则用学生 ---")
for T in [0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
    correct = 0
    for b, d in margin_bins.items():
        if b < T:
            correct += d["vote"]  # 跟票
        else:
            correct += d["stu"]   # 用学生
    print(f"  T={T:.2f}: acc={correct/total:.4f} ({correct}/{total})")

# 策略2：margin < T 时跟票，否则学生，但学生置信度低(p<0.6)时也跟票
# 需要学生p_best
print("\n--- 策略：margin<T 或 stu_p<0.6 时跟票 ---")
stu_ps = {}
with open(STU_FILE) as f:
    for line in f:
        r = json.loads(line)
        ranking = r.get("a4_ranking", [])
        top_p = 0
        if ranking:
            top_p = ranking[0].get("p_best", 0)
        stu_ps[r["QuestionId"]] = top_p

for T in [0.1, 0.2, 0.3, 0.4, 0.5]:
    correct = 0
    cnt = 0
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
            margin = (sv[0] - sv[1]) / max(sum(sv), 1) if len(sv) >= 2 else 1.0
            sp = stu_ps.get(qid, 0)
            cnt += 1
            if margin < T or sp < 0.6:
                choice = vote_top
            else:
                choice = stu_top
            if choice == gold:
                correct += 1
    print(f"  T={T:.2f} (or stu_p<0.6): acc={correct/cnt:.4f} ({correct}/{cnt})")
