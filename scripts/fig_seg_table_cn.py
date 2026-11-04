# -*- coding: utf-8 -*-
"""分类型准确率表·中文版：读取 fig_seg_table_data.json，本地渲染（微软雅黑）
输出: scripts/fig_seg_table_cn.png / .pdf (白底黑字 300dpi)
"""
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(HERE, "fig_seg_table_data.json"), encoding="utf-8") as f:
    data = json.load(f)

plt.rcParams.update({
    "font.family": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "font.size": 9,
})

SEC_TITLES = {
    "vote_structure": "1) 票数结构",
    "ncand": "2) 候选数",
    "lang": "3) 主标签（语言）",
    "intent": "4) 意图类型（教师 A1）",
}
ROW_LABELS = {
    "tied-top": "并列最高票", "unique-top": "唯一最高票", "zero+gold": "零票+金标",
    "bug_fix": "缺陷修复", "code_review": "代码审查", "conceptual": "概念解释", "how_to": "操作指南",
}

render = [("head", ("类型", "n", "学生", "票数", "Guard(τ=.40)", "G-V (pp)")),
          ("all", ("全部题目", data["N"], *data["overall"]))]
for sec in data["sections"]:
    render.append(("sec", SEC_TITLES[sec["key"]]))
    for lab, n, s, v, g in sec["rows"]:
        render.append(("row", (ROW_LABELS.get(lab, lab), n, s, v, g)))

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
        for x, txt, ha in [(X_LAB, lab, "left"), (X_N, str(n), "right"),
                           (X_S, fmt(s), "center"), (X_V, fmt(v), "center"),
                           (X_G, fmt(g), "center"), (X_D, f"{(g - v) * 100:+.1f}", "center")]:
            ax.text(x, yc, txt, ha=ha, va="center", fontweight="bold")
    elif kind == "sec":
        ax.add_patch(Rectangle((0.01, yc - RH * 0.48), 0.98, RH * 0.96,
                               facecolor="#E8E8E8", edgecolor="none", zorder=0))
        ax.text(X_LAB, yc, payload, ha="left", va="center",
                fontweight="bold", fontsize=9.5)
    else:
        lab, n, s, v, g = payload
        best = max(s, v, g)
        ax.text(X_LAB, yc, lab, ha="left", va="center")
        ax.text(X_N, yc, str(n), ha="right", va="center", color="#444444")
        for x, val in [(X_S, s), (X_V, v), (X_G, g)]:
            w = "bold" if abs(val - best) < 1e-9 else "normal"
            ax.text(x, yc, fmt(val), ha="center", va="center", fontweight=w)
        ax.text(X_D, yc, f"{(g - v) * 100:+.1f}", ha="center", va="center",
                color="#444444")

# 表尾脚注（两行）
ax.text(0.015, 0.032,
        "Guard(τ=.40)退守：学生 top-1 与最高票候选不一致且分差 p1-p2 < 0.40 时，"
        "改选最高票候选。",
        ha="left", va="center", fontsize=7.5, color="#333333")
ax.text(0.015, 0.012,
        "加粗 = 三者中最优；G-V = Guard − 票数（百分点）。",
        ha="left", va="center", fontsize=7.5, color="#333333")

ax.set_title(f"不同题目类型下的准确率 — val 集 (n={data['N']})",
             fontsize=12, fontweight="bold", pad=10)

for ext in ("png", "pdf"):
    fig.savefig(os.path.join(HERE, f"fig_seg_table_cn.{ext}"), dpi=300,
                facecolor="white", bbox_inches="tight")
print("saved:", os.path.join(HERE, "fig_seg_table_cn.png / .pdf"))
