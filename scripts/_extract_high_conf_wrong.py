#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""提取 margin>0.40 且学生错、票数对的案例（含 A4 推理 + 教师轨迹对照）"""
import json, re
import pandas as pd

STU = "/root/autodl-tmp/student_t3ret_retrieval_val_results.jsonl"
PAY = "/root/autodl-tmp/val_payloads.jsonl"
TEA = "/root/autodl-tmp/teacher_trajectories_t3_retrieval.jsonl"
PARQS = ["/root/autodl-tmp/data/2024.parquet",
         "/root/autodl-tmp/data/2025.parquet",
         "/root/autodl-tmp/data/2026.parquet"]
OUT = "/root/autodl-tmp/high_conf_wrong_cases.jsonl"

# 票数表
frames = [pd.read_parquet(p, columns=["Id", "Score"]) for p in PARQS]
ans = pd.concat(frames, ignore_index=True)
ans_map = dict(zip(ans["Id"].astype(int), ans["Score"].fillna(0).astype(int)))

# 教师轨迹索引
tea_traj = {}
with open(TEA, encoding="utf-8") as f:
    for line in f:
        t = json.loads(line)
        tea_traj[t["QuestionId"]] = t.get("trajectory", {})

def parse_candidates(user_str):
    cands = {}
    parts = re.split(r'\[Candidate ([A-Z])\]', user_str)
    for i in range(1, len(parts), 2):
        cands[parts[i]] = parts[i+1].strip()
    return cands

payloads = {}
with open(PAY, encoding="utf-8") as f:
    for line in f:
        p = json.loads(line)
        payloads[p["QuestionId"]] = p

hits = []
with open(STU, encoding="utf-8") as f:
    for line in f:
        r = json.loads(line)
        if r.get("status") != "ok":
            continue
        a4 = r.get("a4_ranking")
        if not a4 or len(a4) < 2:
            continue
        ps = sorted(a4, key=lambda x: -x.get("p_best", 0))
        margin = ps[0].get("p_best", 0) - ps[1].get("p_best", 0)
        if margin <= 0.40:
            continue
        stu_letter = ps[0]["candidate"]
        gold = r.get("gold_letter")
        if stu_letter == gold:
            continue
        p = payloads.get(r["QuestionId"])
        if not p:
            continue
        vote_letter = None
        max_score = -999
        for letter, aid in p["cand_map"].items():
            sc = ans_map.get(int(aid), 0)
            if sc > max_score or (sc == max_score and (vote_letter is None or letter < vote_letter)):
                max_score = sc
                vote_letter = letter
        if vote_letter != gold:
            continue
        cand_bodies = parse_candidates(p["user"])
        cand_info = {}
        for letter, aid in p["cand_map"].items():
            cand_info[letter] = {
                "score": ans_map.get(int(aid), 0),
                "body": cand_bodies.get(letter, "")[:1500]
            }
        # 学生 A4 完整输出
        a4_preview = r.get("a4_preview", "")
        try:
            a4_full = json.loads(a4_preview) if a4_preview else {}
        except Exception:
            a4_full = {"raw": a4_preview}
        qid = r["QuestionId"]
        hits.append({
            "QuestionId": qid,
            "gold": gold,
            "student_top1": stu_letter,
            "vote_top1": vote_letter,
            "vote_scores": {k: v["score"] for k, v in cand_info.items()},
            "margin": round(margin, 4),
            "title": p["user"].split("\n")[0].replace("Title: ", ""),
            "tags": (re.search(r'Tags: (.+)', p["user"]).group(1)
                     if re.search(r'Tags: (.+)', p["user"]) else ""),
            "question_body": (p["user"].split("Question body:")[1].split("Candidates")[0].strip()[:1500]
                              if "Question body:" in p["user"] else ""),
            "candidates": cand_info,
            "student_a4": a4_full,
            "student_disputed": r.get("disputed"),
            "teacher_trajectory": tea_traj.get(qid, {}),
        })

hits.sort(key=lambda x: -x["margin"])
with open(OUT, "w", encoding="utf-8") as f:
    for h in hits[:10]:
        f.write(json.dumps(h, ensure_ascii=False) + "\n")

print(f"total hits: {len(hits)}")
print(f"saved top 10 -> {OUT}")
for h in hits[:10]:
    print(f"  Q{h['QuestionId']} gold={h['gold']} stu={h['student_top1']} vote={h['vote_top1']} margin={h['margin']} scores={h['vote_scores']}")
