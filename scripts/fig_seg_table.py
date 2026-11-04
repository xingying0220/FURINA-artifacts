# -*- coding: utf-8 -*-
"""论文图：不同题目类型下 Student / Votes / Guard(τ=0.45) 准确率表
切片: 票数结构 / 候选数 / 主标签语言 / 意图类型(教师A1)
数据: val 集 1857 题; Guard = 学生top1≠票数最高 且 p1-p2<0.45 时改选票数最高者
输出: /root/autodl-tmp/fig_seg_table.png / .pdf (白底黑字 300dpi)
"""
import json
import re
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

PARQUETS = ["/root/autodl-tmp/data/2024.parquet",
            "/root/autodl-tmp/data/2025.parquet",
            "/root/autodl-tmp/data/2026.parquet"]
RESULTS = "/root/autodl-tmp/student_t3ret_retrieval_val_results.jsonl"
PAYLOADS = "/root/autodl-tmp/val_payloads.jsonl"
TEACHER = "/root/autodl-tmp/teacher_val_trajectories.jsonl"
TAU = 0.40

# ---------- 数据计算（与 _seg_table.py 完全一致） ----------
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
N = len(df)
print(f"N={N}  student={df.stu.mean():.4f}  votes={df.vot.mean():.4f}  guard={df.grd.mean():.4f}")

LANGS = ["python", "javascript", "java", "c#", "c++", "php", "android", "html", "jquery", "python-3.x"]
df["lang"] = df.tag.map(lambda t: t if t in LANGS else "other")

def agg(col):
    out = []
    for k, d in df.groupby(col):
        out.append((str(k), len(d), d.stu.mean(), d.vot.mean(), d.grd.mean()))
    return out

seg_order = ["tied-top", "unique-top", "zero+gold"]
seg_map = {x[0]: x for x in agg("seg")}
sections = []
sections.append(("1) Vote structure",
                 [seg_map[k] for k in seg_order if k in seg_map]))

nc = [x for x in agg("ncand") if x[0] in ("2", "3", "4", "5")]
sub = df[df.ncand >= 6]
nc.append(("≥6", len(sub), sub.stu.mean(), sub.vot.mean(), sub.grd.mean()))
nc.sort(key=lambda x: x[0])
sections.append(("2) Number of candidates", nc))

sections.append(("3) Primary tag (language)",
                 sorted(agg("lang"), key=lambda x: -x[1])))

sections.append(("4) Intent type (teacher A1)",
                 sorted(agg("intent"), key=lambda x: -x[1])))

# ---------- 渲染 ----------
plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans"})

render = []  # (kind, payload); kind: head / all / sec / row
render.append(("head", ("Segment", "n", "Student", "Votes", "Guard(τ=.40)", "G−V (pp)")))
render.append(("all", ("ALL questions", N, df.stu.mean(), df.vot.mean(), df.grd.mean())))
for title, items in sections:
    render.append(("sec", title))
    for lab, n, s, v, g in items:
        render.append(("row", (lab, n, s, v, g)))

n_rows = len(render)
FIG_W, FIG_H = 7.0, 9.0
TOP, BOT = 0.945, 0.055
RH = (TOP - BOT) / n_rows

fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
fig.subplots_adjust(left=0.005, right=0.995, top=0.962, bottom=0.02)
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.axis("off")

X_LAB, X_N, X_S, X_V, X_G, X_D = 0.015, 0.46, 0.565, 0.685, 0.795, 0.935

def y_center(i):
    return TOP - (i + 0.5) * RH

def fmt(v):
    return f"{v:.3f}"

for i, (kind, payload) in enumerate(render):
    yc = y_center(i)
    if kind == "head":
        for x, txt, ha in [(X_LAB, payload[0], "left"), (X_N, payload[1], "right"),
                           (X_S, payload[2], "center"), (X_V, payload[3], "center"),
                           (X_G, payload[4], "center"), (X_D, payload[5], "center")]:
            ax.text(x, yc, txt, ha=ha, va="center", fontweight="bold", fontsize=9.5)
        ax.plot([0.01, 0.99], [yc - RH * 0.55, yc - RH * 0.55],
                color="black", lw=1.0)
    elif kind == "all":
        ax.add_patch(Rectangle((0.01, yc - RH * 0.48), 0.98, RH * 0.96,
                               facecolor="#F2F2F2", edgecolor="none", zorder=0))
        lab, n, s, v, g = payload
        ax.text(X_LAB, yc, lab, ha="left", va="center", fontweight="bold")
        ax.text(X_N, yc, str(n), ha="right", va="center", fontweight="bold")
        ax.text(X_S, yc, fmt(s), ha="center", va="center", fontweight="bold")
        ax.text(X_V, yc, fmt(v), ha="center", va="center", fontweight="bold")
        ax.text(X_G, yc, fmt(g), ha="center", va="center", fontweight="bold")
        ax.text(X_D, yc, f"{(g - v) * 100:+.1f}", ha="center", va="center",
                fontweight="bold")
    elif kind == "sec":
        ax.add_patch(Rectangle((0.01, yc - RH * 0.48), 0.98, RH * 0.96,
                               facecolor="#E8E8E8", edgecolor="none", zorder=0))
        ax.text(X_LAB, yc, payload, ha="left", va="center",
                fontweight="bold", fontsize=9.5)
    else:
        lab, n, s, v, g = payload
        best = max(s, v, g)
        vals = [(X_S, s), (X_V, v), (X_G, g)]
        ax.text(X_LAB, yc, lab, ha="left", va="center")
        ax.text(X_N, yc, str(n), ha="right", va="center", color="#444444")
        for x, val in vals:
            w = "bold" if abs(val - best) < 1e-9 else "normal"
            ax.text(x, yc, fmt(val), ha="center", va="center", fontweight=w)
        ax.text(X_D, yc, f"{(g - v) * 100:+.1f}", ha="center", va="center",
                color="#444444")

# 表尾脚注（两行，避免溢出坐标区）
ax.text(0.015, 0.032,
        "Guard(τ=.40): student top-1 is overridden by the top-voted candidate iff "
        "student top-1 ≠ vote top and margin p₁ − p₂ < 0.40.",
        ha="left", va="center", fontsize=7.5, color="#333333")
ax.text(0.015, 0.012,
        "Bold = best of the three.  G−V = guard − votes (pp).",
        ha="left", va="center", fontsize=7.5, color="#333333")

ax.set_title(f"Accuracy by question type — val set (n={N})",
             fontsize=12, fontweight="bold", pad=10)

for ext in ("png", "pdf"):
    fig.savefig(f"/root/autodl-tmp/fig_seg_table.{ext}", dpi=300,
                facecolor="white", bbox_inches="tight")
print("saved: /root/autodl-tmp/fig_seg_table.png / .pdf")
