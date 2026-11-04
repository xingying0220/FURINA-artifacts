#!/usr/bin/env python3
"""确认247道金标=票数最高但师生都错的题的margin分布"""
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

tea = {}
with open("/root/autodl-tmp/teacher_val_trajectories.jsonl") as f:
    for line in f:
        t = json.loads(line)
        tea[t["QuestionId"]] = t

target = []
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
        t = tea.get(qid)
        tea_top = None
        if t:
            trank = t.get("trajectory", {}).get("ranking", [])
            if trank:
                tea_top = trank[0].get("candidate") or trank[0].get("answer_id")
        tea_ok = tea_top == gold if tea_top else None
        if not r.get("correct") and tea_ok is False and vote_top == gold:
            target.append({"qid": qid, "gold": gold, "v_margin": round(v_margin,3),
                           "scores": vote_scores})

print(f"金标=票数最高 且 师生都错: {len(target)} 题")

# margin分布
print("\n--- 票数margin分布 ---")
ge04 = sum(1 for c in target if c["v_margin"] >= 0.4)
ge03 = sum(1 for c in target if c["v_margin"] >= 0.3)
print(f"  margin >= 0.4: {ge04} ({ge04/len(target):.1%})")
print(f"  margin >= 0.3: {ge03} ({ge03/len(target):.1%})")
print(f"  margin < 0.3: {len(target)-ge03} ({(len(target)-ge03)/len(target):.1%})")

# 如果VOTE STRATEGY生效(margin>=0.4跟票)，能救回多少
print(f"\n如果 margin>=0.4 跟票生效，可救回 {ge04} 题")
print(f"当前学生准确率: 1192/1857 = {1192/1857:.4f}")
print(f"救回后: {(1192+ge04)}/1857 = {(1192+ge04)/1857:.4f}")
