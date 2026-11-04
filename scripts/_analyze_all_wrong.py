#!/usr/bin/env python3
"""提取所有学生错+票数对的案例，分析失败模式分布"""
import json, re
from collections import Counter

STU_FILE = "/root/autodl-tmp/student_t3ret_retrieval_val_results.jsonl"
VAL_FILE = "/root/autodl-tmp/val_payloads.jsonl"
PARTS = ["/root/autodl-tmp/data/2024.parquet", "/root/autodl-tmp/data/2025.parquet", "/root/autodl-tmp/data/2026.parquet"]

# 加载票数
import pyarrow.parquet as pq
id2score = {}
for p in PARTS:
    t = pq.read_table(p, columns=["Id", "Score"])
    ids = t.column("Id").to_pylist()
    scores = t.column("Score").to_pylist()
    for i, s in zip(ids, scores):
        id2score[i] = s
print("votes loaded:", len(id2score))

# 加载 val payloads: QuestionId -> user, cand_map
val = {}
with open(VAL_FILE) as f:
    for line in f:
        r = json.loads(line)
        val[r["QuestionId"]] = r

# 解析候选正文
def parse_cands(user_str):
    cands = {}
    for m in re.finditer(r"Candidate\s+([A-Z])\s*[:\-]?\s*(.*?)(?=\nCandidate\s+[A-Z]|\Z)", user_str, re.DOTALL):
        cands[m.group(1)] = m.group(2).strip()
    return cands

# 加载学生结果
stu = {}
with open(STU_FILE) as f:
    for line in f:
        r = json.loads(line)
        stu[r["QuestionId"]] = r

# 找出学生错+票数对
wrong_cases = []
for qid, r in stu.items():
    if r.get("correct"):
        continue
    gold = r.get("gold_letter")
    stu_top = r.get("student_top_letter")
    if not gold or not stu_top or gold == stu_top:
        continue
    v = val.get(qid)
    if not v:
        continue
    cand_map = v.get("cand_map", {})
    vote_scores = {}
    for letter, aid in cand_map.items():
        vote_scores[letter] = id2score.get(aid, 0)
    vote_top = max(vote_scores, key=vote_scores.get)
    if vote_top != gold:
        continue  # 只保留票数对的
    # margin
    sv = sorted(vote_scores.values(), reverse=True)
    margin = (sv[0] - sv[1]) / max(sum(sv), 1) if len(sv) >= 2 else 1.0
    # 学生A4 reason
    a4_prev = r.get("a4_preview", "")
    try:
        a4j = json.loads(a4_prev) if a4_prev else {}
    except:
        a4j = {}
    ranking = a4j.get("ranking", [])
    stu_reasons = {}
    stu_ps = {}
    for x in ranking:
        stu_reasons[x.get("candidate")] = x.get("reason", "")
        stu_ps[x.get("candidate")] = x.get("p_best", 0)
    wrong_cases.append({
        "qid": qid,
        "gold": gold,
        "stu": stu_top,
        "vote": vote_top,
        "vote_scores": vote_scores,
        "margin": round(margin, 3),
        "stu_p": stu_ps.get(stu_top, 0),
        "stu_reason": stu_reasons.get(stu_top, "")[:120],
        "gold_reason": stu_reasons.get(gold, "")[:120],
        "title": v.get("title", "")[:60],
        "tags": v.get("tags", "")[:50],
    })

print(f"\n学生错+票数对 总数: {len(wrong_cases)}")

# margin 分布
print("\n--- margin 分布 ---")
bins = [(0, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 0.4), (0.4, 0.5), (0.5, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 0.9), (0.9, 1.01)]
for lo, hi in bins:
    cnt = sum(1 for c in wrong_cases if lo <= c["margin"] < hi)
    print(f"  [{lo:.1f}, {hi:.1f}): {cnt}")

# 学生置信度分布
print("\n--- 学生 top1 p_best 分布 ---")
pbins = [(0, 0.5), (0.5, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 0.9), (0.9, 0.95), (0.95, 1.01)]
for lo, hi in pbins:
    cnt = sum(1 for c in wrong_cases if lo <= c["stu_p"] < hi)
    print(f"  [{lo:.2f}, {hi:.2f}): {cnt}")

# 学生reason关键词分析
print("\n--- 学生A4 reason 高频模式 ---")
keywords = ["non-existent", "nonexistent", "invalid", "fail", "deprecated", "wrong", "incorrect",
            "misdiagnos", "invent", "does not exist", "not exist", "AND", "OR", "semantic",
            "edge case", "root cause", "mechanism"]
for kw in keywords:
    cnt = sum(1 for c in wrong_cases if kw.lower() in c["stu_reason"].lower() or kw.lower() in c["gold_reason"].lower())
    print(f"  '{kw}': {cnt}")

# 输出所有案例列表（按margin降序）
wrong_cases.sort(key=lambda x: -x["margin"])
print(f"\n--- 全部 {len(wrong_cases)} 个案例（按margin降序，前50） ---")
for c in wrong_cases[:50]:
    print(f"  Q{c['qid']} gold={c['gold']} stu={c['stu']} vote={c['vote']} margin={c['margin']} sp={c['stu_p']} | {c['title'][:45]}")
    print(f"      stu_reason: {c['stu_reason'][:90]}")

# 保存完整列表
with open("/root/autodl-tmp/scripts/all_wrong_cases.json", "w") as f:
    json.dump(wrong_cases, f, ensure_ascii=False, indent=2)
print(f"\n完整列表已保存: /root/autodl-tmp/scripts/all_wrong_cases.json ({len(wrong_cases)} 条)")
