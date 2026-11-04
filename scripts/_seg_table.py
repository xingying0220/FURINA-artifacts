# -*- coding: utf-8 -*-
"""论文表：不同题目类型下 学生/票数/guard(τ=0.45) 的准确率
切片: 票数分段 / 候选数 / 主标签语言 / 意图类型(教师A1) / 有无采纳金标
"""
import json
import re
import pandas as pd

PARQUETS = ["/root/autodl-tmp/data/2024.parquet",
            "/root/autodl-tmp/data/2025.parquet",
            "/root/autodl-tmp/data/2026.parquet"]
RESULTS = "/root/autodl-tmp/student_t3ret_retrieval_val_results.jsonl"
PAYLOADS = "/root/autodl-tmp/val_payloads.jsonl"
TEACHER = "/root/autodl-tmp/teacher_val_trajectories.jsonl"
TAU = 0.45

score = {}
for pq in PARQUETS:
    df = pd.read_parquet(pq, columns=["Id", "Score"])
    for i, s in zip(df["Id"], df["Score"]):
        score[int(i)] = int(s)

def vote_top(cand_map):
    return sorted(cand_map.items(), key=lambda kv: (-score.get(int(kv[1]), 0), kv[0]))[0][0]

payloads = {int(json.loads(l)["QuestionId"]): json.loads(l)
            for l in open(PAYLOADS, encoding="utf-8")}

# 教师 A1 intent
intent = {}
try:
    for line in open(TEACHER, encoding="utf-8"):
        r = json.loads(line)
        qid = int(r.get("QuestionId", -1))
        prof = None
        tr = r.get("trajectory") or {}
        prof = tr.get("profile") or r.get("profile") or (r.get("a1") or {}).get("profile")
        if prof and isinstance(prof, dict):
            it = prof.get("intent_type")
            if it:
                intent[qid] = str(it)
except FileNotFoundError:
    print("teacher_val_trajectories 不存在, 意图切片跳过")
if not intent:
    # 尝试打印首行结构帮助调试
    for line in open(TEACHER, encoding="utf-8"):
        r = json.loads(line)
        print("teacher keys:", list(r.keys())[:12])
        break

def main_tag(p):
    m = re.search(r"^Tags:\s*([^\n]+)$", p.get("user", "") or "", re.MULTILINE)
    if not m:
        return None
    tags = re.findall(r"<([^>]+)>", m.group(1))
    return tags[0] if tags else None

rows = []
for line in open(RESULTS, encoding="utf-8"):
    r = json.loads(line)
    if r.get("status") != "ok":
        continue
    qid = int(r["QuestionId"])
    p = payloads.get(qid)
    if not p:
        continue
    vt = vote_top(p["cand_map"])
    rank = sorted(r["a4_ranking"], key=lambda x: -x.get("p_best", 0.0))
    p1 = rank[0].get("p_best", 0.0)
    p2 = rank[1].get("p_best", 0.0) if len(rank) > 1 else 0.0
    top1, gold = r["student_top_letter"], r["gold_letter"]
    sel = vt if (top1 != vt and (p1 - p2) < TAU) else top1
    nc = len(p["cand_map"])
    sv = score.get(int(p["cand_map"].get(vt, -1)), 0)
    acc = bool(p.get("accepted"))
    row = dict(qid=qid, gold=gold,
               stu=(top1 == gold), vot=(vt == gold), grd=(sel == gold),
               vt_score=sv, ncand=nc, accepted=acc, tag=main_tag(p),
               intent=intent.get(qid))
    if sv == 0:
        row["seg"] = "zero+gold" if acc else "zero-nogold"
    elif nc == 1:
        row["seg"] = "single"
    elif all(score.get(int(a), 0) == sv for k, a in p["cand_map"].items() if k != vt):
        row["seg"] = "tied-top"
    else:
        row["seg"] = "unique-top"
    rows.append(row)

df = pd.DataFrame(rows)
N = len(df)
print(f"N={N}  student={df.stu.mean():.4f}  votes={df.vot.mean():.4f}  guard={df.grd.mean():.4f}")

def show(title, sub):
    g = df.groupby(sub)
    print(f"\n== {title} ==")
    print(f"{'类型':<16}{'n':>5}  {'student':>8}  {'votes':>8}  {'guard':>8}  {'s-v':>7}")
    for k, d in g:
        print(f"{str(k):<16}{len(d):>5}  {d.stu.mean():>8.4f}  {d.vot.mean():>8.4f}  "
              f"{d.grd.mean():>8.4f}  {d.stu.mean()-d.vot.mean():>+7.1%}")

show("1) 票数分段", "seg")
show("2) 候选数", "ncand")
show("3) 有无采纳金标", "accepted")

df["lang"] = df.tag.map(lambda t: t if t in ("python", "javascript", "java", "c#", "c++", "php", "android", "html", "jquery", "python-3.x") else "other")
show("4) 主标签语言(top10+other)", "lang")
if df.intent.notna().any():
    show("5) 意图类型(教师A1)", "intent")
