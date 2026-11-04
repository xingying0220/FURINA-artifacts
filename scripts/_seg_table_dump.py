# -*- coding: utf-8 -*-
"""导出 fig_seg_table 分段数据为 JSON（供本地中文版渲染用）"""
import json
import re
import pandas as pd

PARQUETS = ["/root/autodl-tmp/data/2024.parquet",
            "/root/autodl-tmp/data/2025.parquet",
            "/root/autodl-tmp/data/2026.parquet"]
RESULTS = "/root/autodl-tmp/student_t3ret_retrieval_val_results.jsonl"
PAYLOADS = "/root/autodl-tmp/val_payloads.jsonl"
TEACHER = "/root/autodl-tmp/teacher_val_trajectories.jsonl"
TAU = 0.40

score = {}
for pq in PARQUETS:
    dfp = pd.read_parquet(pq, columns=["Id", "Score"])
    for i, s in zip(dfp["Id"], dfp["Score"]):
        score[int(i)] = int(s)

def vote_top(cand_map):
    return sorted(cand_map.items(), key=lambda kv: (-score.get(int(kv[1]), 0), kv[0]))[0][0]

payloads = {int(json.loads(l)["QuestionId"]): json.loads(l)
            for l in open(PAYLOADS, encoding="utf-8")}

intent = {}
for line in open(TEACHER, encoding="utf-8"):
    r = json.loads(line)
    qid = int(r.get("QuestionId", -1))
    tr = r.get("trajectory") or {}
    prof = tr.get("profile") or r.get("profile") or (r.get("a1") or {}).get("profile")
    if prof and isinstance(prof, dict) and prof.get("intent_type"):
        intent[qid] = str(prof["intent_type"])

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
    row = dict(qid=qid, stu=(top1 == gold), vot=(vt == gold), grd=(sel == gold),
               ncand=nc, tag=main_tag(p), intent=intent.get(qid))
    if sv == 0:
        row["seg"] = "zero+gold"
    elif nc == 1:
        row["seg"] = "single"
    elif all(score.get(int(a), 0) == sv for k, a in p["cand_map"].items() if k != vt):
        row["seg"] = "tied-top"
    else:
        row["seg"] = "unique-top"
    rows.append(row)

df = pd.DataFrame(rows)
LANGS = ["python", "javascript", "java", "c#", "c++", "php", "android", "html", "jquery", "python-3.x"]
df["lang"] = df.tag.map(lambda t: t if t in LANGS else "other")

def agg(col):
    return [[str(k), int(len(d)), float(d.stu.mean()), float(d.vot.mean()), float(d.grd.mean())]
            for k, d in df.groupby(col)]

seg_map = {x[0]: x for x in agg("seg")}
nc = [x for x in agg("ncand") if x[0] in ("2", "3", "4", "5")]
sub = df[df.ncand >= 6]
nc.append(["≥6", int(len(sub)), float(sub.stu.mean()), float(sub.vot.mean()), float(sub.grd.mean())])
nc.sort(key=lambda x: x[0])

data = {
    "N": int(len(df)),
    "overall": [float(df.stu.mean()), float(df.vot.mean()), float(df.grd.mean())],
    "sections": [
        {"key": "vote_structure",
         "rows": [seg_map[k] for k in ("tied-top", "unique-top", "zero+gold") if k in seg_map]},
        {"key": "ncand", "rows": nc},
        {"key": "lang", "rows": sorted(agg("lang"), key=lambda x: -x[1])},
        {"key": "intent", "rows": sorted(agg("intent"), key=lambda x: -x[1])},
    ],
}
with open("/root/autodl-tmp/fig_seg_table_data.json", "w", encoding="utf-8") as f:
    json.dump(data, f, ensure_ascii=False, indent=1)
print("saved fig_seg_table_data.json  N=", data["N"])
