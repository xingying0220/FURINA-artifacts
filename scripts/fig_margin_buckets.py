# -*- coding: utf-8 -*-
"""论文图 A：margin 分桶胜率曲线（分歧题内 学生 vs 票数）
v2: 类别槽位轴 + 稀疏桶只画点不连线 + 标注简化
输出: /root/autodl-tmp/fig_margin_buckets.{png,pdf}  白底黑字, 300dpi, 黑白友好
"""
import json
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PARQUETS = ["/root/autodl-tmp/data/2024.parquet",
            "/root/autodl-tmp/data/2025.parquet",
            "/root/autodl-tmp/data/2026.parquet"]
RESULTS = "/root/autodl-tmp/student_t3ret_retrieval_val_results.jsonl"
PAYLOADS = "/root/autodl-tmp/val_payloads.jsonl"
TAU = 0.40
DISPUTED_LINE = 0.15
OUT = "/root/autodl-tmp/fig_margin_buckets"

score = {}
for pq in PARQUETS:
    df = pd.read_parquet(pq, columns=["Id", "Score"])
    for i, s in zip(df["Id"], df["Score"]):
        score[int(i)] = int(s)

def vote_top(cand_map):
    return sorted(cand_map.items(), key=lambda kv: (-score.get(int(kv[1]), 0), kv[0]))[0][0]

payloads = {int(json.loads(l)["QuestionId"]): json.loads(l)
            for l in open(PAYLOADS, encoding="utf-8")}

items = []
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
    if r["student_top_letter"] != vt:          # 仅分歧题
        items.append((p1 - p2, r["student_top_letter"] == r["gold_letter"],
                      vt == r["gold_letter"]))

# 桶：等宽 0.05 主体，两端合并稀疏尾部
edges = [0.00, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.60, 0.71]
labels = ["<0.10", ".10–.15", ".15–.20", ".20–.25", ".25–.30", ".30–.35",
          ".35–.40", ".40–.45", ".45–.50", ".50–.60", "≥.60"]
xs, st_acc, vo_acc, ns, sparse = [], [], [], [], []
for lo, hi in zip(edges[:-1], edges[1:]):
    g = [it for it in items if lo <= it[0] < hi]
    if not g:
        continue
    n = len(g)
    xs.append(len(xs))
    st_acc.append(sum(it[1] for it in g) / n)
    vo_acc.append(sum(it[2] for it in g) / n)
    ns.append(n)
    sparse.append(n < 15)

# 类别轴上的参考线位置（槽位插值）：桶 k 中心 x=k、宽 1（左边界 k-0.5）
def slot(m):  # margin -> 槽位坐标
    for k in range(len(edges) - 1):
        if edges[k] <= m < edges[k + 1]:
            frac = (m - edges[k]) / (edges[k + 1] - edges[k])
            if frac == 0 and k > 0:
                return k - 0.5        # 恰在桶边界：画在 k-1 与 k 的交界
            return k - 0.5 + frac     # 桶内线性插值
    return len(xs) - 0.5

x_tau, x_disp = slot(TAU), slot(DISPUTED_LINE)
band_lo, band_hi = slot(0.40), slot(0.45)

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 10.5, "axes.linewidth": 0.9,
    "axes.spines.top": False, "axes.spines.right": False,
})
fig, ax = plt.subplots(figsize=(6.2, 3.4), dpi=300)

ax.axvspan(band_lo, band_hi, color="#E8E8E8", zorder=0)
ax.axvline(x_tau, color="black", lw=1.1, ls="--", zorder=1)
ax.axvline(x_disp, color="black", lw=0.9, ls=":", zorder=1)

# 主线：仅 n>=15 的桶连线；稀疏桶散点不连线
dense_x = [x for x, s in zip(xs, sparse) if not s]
ax.plot(dense_x, [a for a, s in zip(st_acc, sparse) if not s],
        "-o", color="black", lw=1.4, ms=6, mfc="black", mec="black",
        zorder=3, label="Student (distilled arbiter)")
ax.plot(dense_x, [a for a, s in zip(vo_acc, sparse) if not s],
        "-s", color="black", lw=1.4, ms=6, mfc="white", mec="black",
        zorder=3, label="Vote baseline")
ax.plot([x for x, s in zip(xs, sparse) if s],
        [a for a, s in zip(st_acc, sparse) if s],
        "o", ms=6, mfc="white", mec="black", zorder=4)
ax.plot([x for x, s in zip(xs, sparse) if s],
        [a for a, s in zip(vo_acc, sparse) if s],
        "s", ms=6, mfc="white", mec="black", zorder=4)

# 顶部标注（不压数据）
ymax = 0.86
ax.text(x_tau - 0.12, ymax, rf"$\tau$={TAU:.2f}", rotation=90, va="top",
        ha="right", fontsize=9, fontstyle="italic")
ax.text(x_disp + 0.12, ymax, "disputed\n(0.15)", rotation=90, va="top",
        ha="left", fontsize=8.5, fontstyle="italic")
ax.text((band_lo + band_hi) / 2, 0.175, "crossover", ha="center", fontsize=8.5)

ax.set_xticks(xs)
ax.set_xticklabels(labels, fontsize=8, rotation=30, ha="right")
ax.set_xlabel(r"Decision margin  p$_1$ − p$_2$", fontsize=9.5)
ax.set_ylabel("Accuracy on disagreement questions", fontsize=10)
ax.set_ylim(0.15, ymax)
ax.set_xlim(-0.5, len(xs) - 0.5)
ax.legend(frameon=False, fontsize=9.5, loc="lower left")
fig.tight_layout()
fig.savefig(OUT + ".png", dpi=300, bbox_inches="tight")
fig.savefig(OUT + ".pdf", bbox_inches="tight")
print("saved:", OUT + ".png / .pdf")
