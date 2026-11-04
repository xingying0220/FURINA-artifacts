#!/usr/bin/env python3
"""分析双低难题（v_margin<0.4 且 p_margin<0.4）的失败模式"""
import json, re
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

# 加载教师轨迹
tea = {}
with open("/root/autodl-tmp/teacher_val_trajectories.jsonl") as f:
    for line in f:
        t = json.loads(line)
        tea[t["QuestionId"]] = t

hard_cases = []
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
        # 双低难题
        if v_margin < 0.4 and p_margin < 0.4:
            stu_reason = ""
            for x in ranking:
                if (x.get("candidate") or x.get("answer_id")) == stu_top:
                    stu_reason = x.get("reason", "")
            t = tea.get(qid)
            tea_top = None
            tea_a2 = {}
            if t:
                traj = t.get("trajectory", {})
                trank = traj.get("ranking", [])
                if trank:
                    tea_top = trank[0].get("candidate") or trank[0].get("answer_id")
                tea_a2 = traj.get("examinations", {})
            hard_cases.append({
                "qid": qid, "gold": gold, "stu": stu_top, "vote": vote_top,
                "v_margin": round(v_margin,3), "p_margin": round(p_margin,3),
                "vote_scores": vote_scores,
                "stu_ok": stu_top == gold, "vote_ok": vote_top == gold,
                "tea_top": tea_top, "tea_ok": tea_top == gold if tea_top else None,
                "stu_reason": stu_reason[:100],
                "tea_a2_gold": tea_a2.get(gold, {}).get("code_verifiable") if isinstance(tea_a2.get(gold), dict) else None,
                "title": v.get("title", "")[:50],
                "tags": v.get("tags", "")[:40],
            })

N = len(hard_cases)
print(f"双低难题总数: {N}")
print(f"学生正确: {sum(c['stu_ok'] for c in hard_cases)} ({sum(c['stu_ok'] for c in hard_cases)/N:.3f})")
print(f"票数正确: {sum(c['vote_ok'] for c in hard_cases)} ({sum(c['vote_ok'] for c in hard_cases)/N:.3f})")
tea_ok = [c for c in hard_cases if c["tea_ok"] is not None]
print(f"教师正确: {sum(c['tea_ok'] for c in tea_ok)} ({sum(c['tea_ok'] for c in tea_ok)/len(tea_ok):.3f})")

# 学生和票数的关系
both_wrong = sum(1 for c in hard_cases if not c["stu_ok"] and not c["vote_ok"])
stu_only = sum(1 for c in hard_cases if c["stu_ok"] and not c["vote_ok"])
vote_only = sum(1 for c in hard_cases if not c["stu_ok"] and c["vote_ok"])
both_ok = sum(1 for c in hard_cases if c["stu_ok"] and c["vote_ok"])
print(f"\n学生x票数: 都对={both_ok}, 仅学生={stu_only}, 仅票数={vote_only}, 都错={both_wrong}")

# 学生错的案例中，教师是否选对
stu_wrong = [c for c in hard_cases if not c["stu_ok"]]
tea_correct_when_stu_wrong = sum(1 for c in stu_wrong if c["tea_ok"])
print(f"\n学生错的 {len(stu_wrong)} 题中，教师选对: {tea_correct_when_stu_wrong}")
tea_wrong_when_stu_wrong = sum(1 for c in stu_wrong if c["tea_ok"] is False)
print(f"学生错的 {len(stu_wrong)} 题中，教师也错: {tea_wrong_when_stu_wrong}")

# 学生A4 reason关键词分析
print("\n--- 学生错的案例中，A4 reason关键词 ---")
stu_wrong_reasons = [c["stu_reason"].lower() for c in stu_wrong]
keywords = ["invalid", "fail", "wrong", "incorrect", "non-existent", "invent", "nonexistent",
            "compile", "syntax", "deprecated", "root cause", "mechanism", "semantic",
            "edge case", "blocker", "practical"]
for kw in keywords:
    cnt = sum(1 for r in stu_wrong_reasons if kw in r)
    if cnt > 0:
        print(f"  '{kw}': {cnt}")

# 教师A2对金标的验证结果分布（学生错的案例）
print("\n--- 学生错的案例中，教师A2对金标的验证 ---")
a2_dist = Counter()
for c in stu_wrong:
    a2_dist[c["tea_a2_gold"]] += 1
for k, v in a2_dist.most_common():
    print(f"  {k}: {v}")

# 输出一些典型案例
print("\n--- 典型双低难题（学生错+教师对，前15）---")
stu_wrong_tea_right = [c for c in stu_wrong if c["tea_ok"]]
for c in stu_wrong_tea_right[:15]:
    print(f"\n  Q{c['qid']} gold={c['gold']} stu={c['stu']} vote={c['vote']} tea={c['tea_top']}")
    print(f"    v_margin={c['v_margin']} p_margin={c['p_margin']} scores={c['vote_scores']}")
    print(f"    title: {c['title']}")
    print(f"    A4 reason: {c['stu_reason']}")
    print(f"    教师A2金标: {c['tea_a2_gold']}")

# 保存
with open("/root/autodl-tmp/scripts/hard_cases_analysis.json", "w") as f:
    json.dump(hard_cases, f, ensure_ascii=False, indent=2)
print(f"\n已保存 hard_cases_analysis.json ({N} 条)")
