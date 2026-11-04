#!/usr/bin/env python3
"""分析师生都错的难题特征"""
import json
from collections import Counter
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

both_wrong = []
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
        t = tea.get(qid)
        tea_top = None
        if t:
            traj = t.get("trajectory", {})
            trank = traj.get("ranking", [])
            if trank:
                tea_top = trank[0].get("candidate") or trank[0].get("answer_id")
        tea_ok = tea_top == gold if tea_top else None
        if not r.get("correct") and tea_ok is False:
            both_wrong.append({
                "qid": qid, "gold": gold, "stu": stu_top, "vote": vote_top, "tea": tea_top,
                "v_margin": round(v_margin,3), "p_margin": round(p_margin,3),
                "vote_scores": vote_scores,
                "tags": v.get("tags", ""),
            })

print(f"师生都错的题数: {len(both_wrong)}")

# 票数margin分布
print("\n--- 票数margin分布 ---")
bins = [(0,0.1),(0.1,0.2),(0.2,0.3),(0.3,0.4),(0.4,0.6),(0.6,1.01)]
for lo, hi in bins:
    sub = [c for c in both_wrong if lo <= c["v_margin"] < hi]
    print(f"  [{lo:.1f},{hi:.1f}): {len(sub)}")

# 票数top和金标的关系
vote_is_gold = sum(1 for c in both_wrong if c["vote"] == c["gold"])
print(f"\n票数=金标: {vote_is_gold}/{len(both_wrong)} ({vote_is_gold/len(both_wrong):.3f})")

# 学生选了哪个？和票数是否一致
stu_eq_vote = sum(1 for c in both_wrong if c["stu"] == c["vote"])
print(f"学生=票数: {stu_eq_vote}/{len(both_wrong)}")

# 金标的票数排名
print("\n--- 金标答案的票数排名 ---")
gold_rank_dist = Counter()
for c in both_wrong:
    sorted_cands = sorted(c["vote_scores"].items(), key=lambda x: -x[1])
    rank = next(i for i,(l,s) in enumerate(sorted_cands) if l == c["gold"])
    gold_rank_dist[rank] += 1
for rank, cnt in sorted(gold_rank_dist.items()):
    print(f"  rank {rank}: {cnt}")

# tags分布
print("\n--- 高频标签 ---")
tag_cnt = Counter()
for c in both_wrong:
    for t in c["tags"].split(","):
        t = t.strip()
        if t: tag_cnt[t] += 1
for tag, cnt in tag_cnt.most_common(15):
    print(f"  {tag}: {cnt}")

# 看看金标票数排名第0（票数最高）但师生都错的——这说明社区选对了但模型和教师都没选
gold_top = [c for c in both_wrong if c["vote"] == c["gold"]]
print(f"\n--- 金标是票数最高但师生都错的: {len(gold_top)} 题 ---")
for c in gold_top[:10]:
    print(f"  Q{c['qid']} gold={c['gold']} stu={c['stu']} tea={c['tea']} scores={c['vote_scores']}")
