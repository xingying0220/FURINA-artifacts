#!/usr/bin/env python3
"""修复：用 a4_ranking 字段而非截断的 a4_preview"""
import json, re
from collections import Counter

STU_FILE = "/root/autodl-tmp/student_t3ret_retrieval_val_results.jsonl"
VAL_FILE = "/root/autodl-tmp/val_payloads.jsonl"
PARTS = ["/root/autodl-tmp/data/2024.parquet", "/root/autodl-tmp/data/2025.parquet", "/root/autodl-tmp/data/2026.parquet"]

import pyarrow.parquet as pq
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

def parse_cands(user_str):
    cands = {}
    for m in re.finditer(r"Candidate\s+([A-Z])\s*[:\-]?\s*(.*?)(?=\nCandidate\s+[A-Z]|\Z)", user_str, re.DOTALL):
        cands[m.group(1)] = m.group(2).strip()
    return cands

wrong_cases = []
with open(STU_FILE) as f:
    for line in f:
        r = json.loads(line)
        if r.get("correct"):
            continue
        gold = r.get("gold_letter")
        stu_top = r.get("student_top_letter")
        if not gold or not stu_top or gold == stu_top:
            continue
        v = val.get(r["QuestionId"])
        if not v:
            continue
        cand_map = v.get("cand_map", {})
        vote_scores = {letter: id2score.get(aid, 0) for letter, aid in cand_map.items()}
        vote_top = max(vote_scores, key=vote_scores.get) if vote_scores else None
        if vote_top != gold:
            continue
        sv = sorted(vote_scores.values(), reverse=True)
        margin = (sv[0] - sv[1]) / max(sum(sv), 1) if len(sv) >= 2 else 1.0
        # 用 a4_ranking 字段（已解析）
        ranking = r.get("a4_ranking", [])
        stu_reasons = {}
        stu_ps = {}
        for x in ranking:
            cand = x.get("candidate") or x.get("answer_id")
            stu_reasons[cand] = x.get("reason", "")
            stu_ps[cand] = x.get("p_best", 0)
        wrong_cases.append({
            "qid": r["QuestionId"],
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

print(f"学生错+票数对 总数: {len(wrong_cases)}")

# stu_p 分布
print("\n--- stu_p 分布 ---")
pbins = [(0,0.01),(0.01,0.5),(0.5,0.6),(0.6,0.7),(0.7,0.8),(0.8,0.9),(0.9,0.95),(0.95,1.01)]
for lo, hi in pbins:
    cnt = sum(1 for c in wrong_cases if lo <= c["stu_p"] < hi)
    print(f"  [{lo:.2f}, {hi:.2f}): {cnt}")

# stu_p=0 检查
zero = [c for c in wrong_cases if c["stu_p"] == 0]
print(f"\nstu_p=0 (A4确实无ranking): {len(zero)}")

# stu_p>=0.6 且学生对金标答案的断言
print("\n--- stu_p>=0.6 中学生对金标答案的断言分类 ---")
gold_assert = Counter()
for c in wrong_cases:
    if c["stu_p"] < 0.6: continue
    gr = c["gold_reason"].lower()
    if any(k in gr for k in ["non-existent", "invent", "nonexistent", "does not exist", "not exist"]):
        gold_assert["声称API不存在"] += 1
    elif any(k in gr for k in ["invalid", "unsupported", "syntax error", "compile", "non-executable"]):
        gold_assert["声称代码无效/编译失败"] += 1
    elif any(k in gr for k in ["fail", "wrong", "incorrect", "broken", "flawed"]):
        gold_assert["声称有缺陷/错误"] += 1
    elif any(k in gr for k in ["deprecated", "outdated"]):
        gold_assert["声称已弃用"] += 1
    elif gr.strip() == "":
        gold_assert["(空)"] += 1
    else:
        gold_assert["其他"] += 1
for k, v in gold_assert.most_common():
    print(f"  {k}: {v}")

# 高margin案例
high = [c for c in wrong_cases if c["margin"] >= 0.9 and c["stu_p"] > 0]
print(f"\n[高margin] margin>=0.9 且 stu_p>0: {len(high)}")

with open("/root/autodl-tmp/scripts/all_wrong_cases_v2.json", "w") as f:
    json.dump(wrong_cases, f, ensure_ascii=False, indent=2)
print(f"已保存 v2: {len(wrong_cases)} 条")
