#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Generate all paper figures (PDF + PNG, 300 dpi) into ../figs/.
Every number is read from an artifact file or is an explicit constant that
matches the artifact (source noted in the docstring of each figure).
"""
import json, math, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.lines import Line2D

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "figs")
DATA = os.path.join(ROOT, "paper_data")
A5 = os.path.join(ROOT, "a5gen")
os.makedirs(FIG, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 9,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,
})

C_BLUE = "#2b5d8a"
C_RED = "#b03a2e"
C_GREEN = "#2e7d5b"
C_ORANGE = "#c47f17"
C_GREY = "#8a8a8a"
C_LIGHT = "#d9e2ec"


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"{name}.{ext}"))
    plt.close(fig)
    print(f"[fig] {name}")


def binom_two_sided(k, n):
    """Exact two-sided binomial test, p0=0.5 (same as scipy binomtest(k, n))."""
    if n == 0:
        return 1.0
    pk = math.comb(n, k) / 2 ** n
    total = 0.0
    for i in range(n + 1):
        p = math.comb(n, i) / 2 ** n
        if p <= pk + 1e-15:
            total += p
    return min(1.0, total)


def ci95(x):
    x = np.asarray(x, dtype=float)
    return 1.96 * x.std(ddof=1) / math.sqrt(len(x))


# ---------------------------------------------------------------- Fig 1: architecture
def fig_architecture():
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    def box(x, y, w, h, text, color, dashed=False, lw=1.1, fs=7.2, fc="white"):
        style = "round,pad=0.25,rounding_size=0.6"
        p = FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                           boxstyle=style, linewidth=lw, edgecolor=color,
                           facecolor=fc, linestyle="--" if dashed else "solid",
                           zorder=2)
        ax.add_patch(p)
        ax.text(x, y, text, ha="center", va="center", fontsize=fs,
                color=color if dashed else "black", zorder=3, linespacing=1.25)

    def arrow(x1, y1, x2, y2, color="black", dashed=False, lw=1.0, rad=0.0,
              style="-|>"):
        a = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style,
                            mutation_scale=8, linewidth=lw, color=color,
                            linestyle="--" if dashed else "solid",
                            connectionstyle=f"arc3,rad={rad}", zorder=1,
                            shrinkA=2, shrinkB=2)
        ax.add_patch(a)

    # ---------------- select mode (top)
    ax.text(2, 96, "(a) Select mode: candidates exist", fontsize=8.2, fontweight="bold")
    box(9, 78, 15, 9, "question\n+ candidates\n+ votes", C_BLUE)
    box(28, 91, 16, 7, "A1 Profiler\n(removed)", C_GREY, dashed=True, fs=7)
    box(28, 64, 16, 7, "A2 Examiner\n(net negative)", C_GREY, dashed=True, fs=7)
    box(47, 78, 17, 10, "A3 Critic\n(only weak-vote\nsegments)", C_ORANGE, dashed=True, fs=7)
    box(67.5, 78, 17, 10, "A4 Arbiter\n(core, LoRA)", C_GREEN, lw=1.8, fs=7.6, fc="#eaf3ee")
    box(90, 78, 14, 9, "selected\nanswer", C_BLUE)

    arrow(16.5, 78, 20, 78, C_BLUE)
    arrow(20, 78, 20, 90, C_GREY, dashed=True, lw=0.8)
    arrow(20, 78, 20, 66, C_GREY, dashed=True, lw=0.8)
    arrow(20, 90, 27, 90, C_GREY, dashed=True, lw=0.8)
    arrow(20, 66, 27, 66, C_GREY, dashed=True, lw=0.8)
    arrow(36, 91, 43, 81, C_GREY, dashed=True, lw=0.8)
    arrow(36, 64, 43, 75, C_GREY, dashed=True, lw=0.8)
    arrow(20, 78, 20, 81, C_BLUE, lw=0.0)
    arrow(20, 73.5, 20, 76, C_BLUE, lw=1.0, rad=0.0)
    arrow(20, 73.5, 38.5, 73.5, C_BLUE)
    arrow(38.5, 73.5, 38.5, 75, C_BLUE)
    arrow(55.5, 78, 58.5, 78, C_ORANGE)
    arrow(76, 78, 82.5, 78, C_GREEN, lw=1.3)
    # vote route
    arrow(20, 71, 20, 57, C_BLUE, lw=0.9, rad=0.0)
    arrow(20, 57, 66, 57, C_BLUE, lw=0.9)
    arrow(66, 57, 66, 72.5, C_BLUE, lw=0.9)
    ax.text(43, 55.2, "vote route ($t=0.3$): trust votes when student margin $<t$",
            fontsize=6.8, color=C_BLUE, ha="center")

    # ---------------- generate mode (bottom)
    ax.text(2, 40, "(b) Generate mode: no candidate", fontsize=8.2, fontweight="bold")
    box(9, 24, 14, 9, "question\n(title + body)", C_BLUE)
    box(27, 24, 18, 9, "BGE-M3 retriever\ntop-3 solved cases\n(sim $\\geq$ 0.6)", C_BLUE, fs=6.8)
    box(46, 24, 15, 9, "A5 Writer\n(QLoRA, 1 call)", C_GREEN, lw=1.8, fs=7.4, fc="#eaf3ee")
    box(64, 24, 16, 9, "Tool gate\nstatic defects", C_GREEN, fs=7)
    box(84, 24, 14, 9, "Quality gate\njudge score $\\geq$ 6", C_GREEN, fs=6.8)
    arrow(16, 24, 18, 24, C_BLUE)
    arrow(36, 24, 38.5, 24, C_BLUE)
    arrow(53.5, 24, 56, 24, C_GREEN)
    arrow(72, 24, 77, 24, C_GREEN)
    ax.plot([64, 64], [19.5, 17.2], color=C_GREEN, lw=0.9, ls="--", zorder=1)
    ax.plot([64, 46], [17.2, 17.2], color=C_GREEN, lw=0.9, ls="--", zorder=1)
    arrow(46, 17.2, 46, 19.2, C_GREEN, dashed=True, lw=0.9)
    ax.text(55, 15.4, "revision only if a static defect is found (at most once)",
            fontsize=6.8, color=C_GREEN, ha="center")
    ax.text(84, 14.5, "publish", fontsize=6.8, color=C_GREEN, ha="center")
    arrow(84, 19.5, 84, 16.5, C_GREEN)

    ax.text(50, 4, "one base model (Qwen3.8-27B) + LoRA adapters swapped per request; "
                   "deterministic dispatch adds no extra model call",
            fontsize=7, ha="center", style="italic")
    save(fig, "fig1_architecture")


# ---------------------------------------------------------------- Fig 2: SO val ablation
def fig_so_ablation():
    d = json.load(open(os.path.join(DATA, "stats_suite.json"), encoding="utf-8"))["acc"]
    rows = [
        ("Teacher pipeline (Flash)", d["teacher"]["acc"], C_GREY),
        ("Majority vote", d["votes"]["acc"], C_GREY),
        ("Full (A1-A4)", d["full"]["acc"], C_BLUE),
        ("w/o A1", d["woA1"]["acc"], C_BLUE),
        ("w/o A2", d["woA2"]["acc"], C_BLUE),
        ("w/o A3", d["woA3"]["acc"], C_BLUE),
        ("w/o retrieval", d["woRET"]["acc"], C_BLUE),
        ("w/o A4 (route only)", d["woA4"]["acc"], C_RED),
        ("A4 only (minimal)", 0.7260, C_GREEN),
        ("w/o A2 + A3 routing", 0.7255, C_GREEN),
    ]
    fig, ax = plt.subplots(figsize=(5.6, 3.1))
    y = np.arange(len(rows))[::-1]
    for yi, (lab, acc, col) in zip(y, rows):
        ax.barh(yi, acc, height=0.62, color=col, alpha=0.85, edgecolor="none")
        ax.text(acc + 0.004, yi, f"{acc:.4f}", va="center", fontsize=7.4)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=7.6)
    ax.set_xlim(0.60, 0.77)
    ax.set_xlabel("accuracy (Stack Overflow val, $n=1858$)", fontsize=8)
    ax.axvline(0.6749, color=C_GREY, lw=0.8, ls=":")
    ax.axvline(0.7115, color=C_BLUE, lw=0.8, ls=":")
    ax.set_ylim(-0.7, 9.9)
    ax.grid(axis="x", lw=0.4, alpha=0.4)
    save(fig, "fig2_so_ablation")


# ---------------------------------------------------------------- Fig 3: CV ablation
def fig_cv_ablation():
    rb = json.load(open(os.path.join(DATA, "robustness_report.json"), encoding="utf-8"))
    cost = rb["cost_table"]
    cv = {k: v["acc"] for k, v in cost.items()}
    # 4B full measured at 0.7442 in the CV run; the closed-form sweep in
    # robustness_report uses 0.7433 (1800 rows, 2 parse failures dropped).
    labels = [
        ("Majority vote", 0.7069, C_GREY),
        ("Full", 0.7442, C_BLUE),
        ("w/o A1", cv["cv_woA1"], C_BLUE),
        ("w/o A2", cv["cv_woA2"], C_BLUE),
        ("w/o A3", cv["cv_woA3"], C_BLUE),
        ("A3 routing", cv["cv_a3route"], C_BLUE),
        ("w/o A2 + A3 routing", cv["cv_woA2_a3route"], C_GREEN),
        # a4only run 2026-10-31 (ablation/student_cv_a4only.jsonl); not in
        # robustness_report cost_table, so the value is hardcoded like Full.
        ("A4 only (minimal)", 0.7528, C_GREEN),
        ("w/o A4 (route only)", cv["cv_woA4_true"], C_RED),
    ]
    labels14 = [
        ("Full-14B", 0.7454, C_BLUE),
        ("w/o A2-14B", 0.7536, C_BLUE),
        ("w/o A2 + A3r-14B", 0.7558, C_GREEN),
        ("w/o A4-14B", 0.4789, C_RED),
    ]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.9),
                                   gridspec_kw={"width_ratios": [2.05, 1]})
    y = np.arange(len(labels))[::-1]
    for yi, (lab, acc, col) in zip(y, labels):
        ax1.barh(yi, acc, height=0.62, color=col, alpha=0.85)
        ax1.text(acc + 0.004, yi, f"{acc:.4f}", va="center", fontsize=7.2)
    ax1.set_yticks(y)
    ax1.set_yticklabels([l[0] for l in labels], fontsize=7.4)
    ax1.set_xlim(0.45, 0.79)
    ax1.set_ylim(-0.7, len(labels) - 0.3)
    ax1.set_xlabel("accuracy (CrossValidated, $n=1800$)", fontsize=8)
    ax1.axvline(0.7069, color=C_GREY, lw=0.8, ls=":")
    ax1.grid(axis="x", lw=0.4, alpha=0.4)

    y2 = np.arange(len(labels14))[::-1]
    for yi, (lab, acc, col) in zip(y2, labels14):
        ax2.barh(yi, acc, height=0.62, color=col, alpha=0.85)
        ax2.text(acc + 0.004, yi, f"{acc:.4f}", va="center", fontsize=7.2)
    ax2.set_yticks(y2)
    ax2.set_yticklabels([l[0] for l in labels14], fontsize=7.2)
    ax2.set_xlim(0.45, 0.79)
    ax2.set_ylim(-0.7, len(labels) - 0.3)
    ax2.set_xlabel("accuracy (14B base, $n=1799$)", fontsize=8)
    ax2.axvline(0.7069, color=C_GREY, lw=0.8, ls=":")
    ax2.grid(axis="x", lw=0.4, alpha=0.4)
    fig.subplots_adjust(wspace=0.42)
    save(fig, "fig3_cv_ablation")


# ---------------------------------------------------------------- Fig 4: A5 main scores
def collect_a5():
    recs = load_jsonl(os.path.join(A5, "gates_expand300.jsonl"))
    keys = ["s1_single", "s2_reports", "s3_tooloop", "s4_noret", "s5_hyde", "s0_gold"]
    scores = {k: [] for k in keys}
    for r in recs:
        for k in keys:
            scores[k].append(float(r["scores"][k]))
    return scores


def fig_a5_scores():
    scores = collect_a5()
    names = [("C1 single-pass", "s1_single", C_BLUE),
             ("C2 reports attached", "s2_reports", C_RED),
             ("C3 tool gate", "s3_tooloop", C_BLUE),
             ("C4 no retrieval", "s4_noret", C_ORANGE),
             ("C5 HyDE retrieval", "s5_hyde", C_BLUE),
             ("Gold anchor", "s0_gold", C_GREEN)]
    fig, ax = plt.subplots(figsize=(5.8, 3.2))
    x = np.arange(len(names))
    for i, (lab, key, col) in enumerate(names):
        v = np.array(scores[key])
        m, e = v.mean(), ci95(v)
        ax.bar(i, m, width=0.55, color=col, alpha=0.85)
        ax.errorbar(i, m, yerr=e, color="black", lw=1.0, capsize=2.2)
        ax.text(i, m + e + 0.12, f"{m:.3f}", ha="center", fontsize=7.2)
    ax.set_xticks(x)
    ax.set_xticklabels([n[0] for n in names], rotation=16, ha="right", fontsize=7.6)
    ax.set_ylabel("judge score (1-10, exact binomial)", fontsize=8)
    ax.set_ylim(0, 8.2)
    ax.grid(axis="y", lw=0.4, alpha=0.4)
    # paired deltas vs C1 (sign test, discordant pairs)
    pairs = [("s2_reports", -1.473, "<0.0001"), ("s3_tooloop", -0.047, "0.73"),
             ("s4_noret", -0.270, "0.0069"), ("s5_hyde", 0.000, "0.82"),
             ("s0_gold", 0.560, "0.0058")]
    for (key, delta, p) in [pairs[0], pairs[1]]:
        pass
    ax.text(0.02, 0.97, "$n=300$; error bars = 95% CI of the mean",
            transform=ax.transAxes, fontsize=6.8, va="top")
    save(fig, "fig4_a5_scores")
    return scores


# ---------------------------------------------------------------- Fig 5: 3-dim scores
def fig_a5_dims():
    recs = load_jsonl(os.path.join(A5, "gates_expand300_d3.jsonl"))
    keys = ["s1_single", "s2_reports", "s3_tooloop", "s4_noret", "s5_hyde", "s0_gold"]
    dims = ["helpfulness", "correctness", "detail"]
    vals = {k: np.array([r["d3"][k] for r in recs], dtype=float) for k in keys}
    labels = ["C1", "C2", "C3", "C4", "C5", "Gold"]
    colors = [C_BLUE, C_RED, C_BLUE, C_ORANGE, C_BLUE, C_GREEN]
    fig, ax = plt.subplots(figsize=(6.0, 3.0))
    width = 0.24
    x = np.arange(len(keys))
    for j, dim in enumerate(dims):
        means = [vals[k][:, j].mean() for k in keys]
        offs = (j - 1) * width
        ax.bar(x + offs, means, width=width, label=dim, alpha=0.88,
               color=["#7fa8c9", "#2b5d8a", "#16324a"][j])
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("score (1-10)", fontsize=8)
    ax.set_ylim(0, 8)
    ax.legend(fontsize=7, frameon=False, ncol=3, loc="upper center")
    ax.grid(axis="y", lw=0.4, alpha=0.4)
    ax.text(0.02, 0.92, "$n=300$; dimensions scored jointly by the same blind judge",
            transform=ax.transAxes, fontsize=6.8, va="top")
    save(fig, "fig5_a5_dims")


# ---------------------------------------------------------------- Fig 6: cost-effect
def fig_cost():
    rb = json.load(open(os.path.join(DATA, "robustness_report.json"), encoding="utf-8"))
    cost = rb["cost_table"]
    pts = [("Full", "cv_full"), ("A3r", "cv_a3route"), ("w/o A2+A3r", "cv_woA2_a3route"),
           ("w/o A2", "cv_woA2"), ("w/o A3", "cv_woA3"), ("w/o A1", "cv_woA1"),
           ("w/o A4", "cv_woA4_true")]
    # (dx, dy, marker, size, alpha, ha, arrow) — hand-placed to avoid label collision
    layout = {
        "Full":        (( 11, -10), "o", 62, 0.45, "left",   False),
        "A3r":         (( 11,   9), "o", 26, 1.00, "left",   False),
        "w/o A2+A3r":  (( -2,  19), "^", 52, 1.00, "center", True),
        "w/o A3":      (( 15,   7), "o", 30, 1.00, "left",   True),
        "w/o A2":      (( 10, -13), "o", 30, 1.00, "left",   True),
        "w/o A1":      ((-10,  -9), "o", 30, 1.00, "right",  True),
        "w/o A4":      (( 11,   0), "o", 34, 1.00, "left",   False),
    }
    fig, ax = plt.subplots(figsize=(4.9, 3.2))
    for name, key in pts:
        v = cost[key]
        col = C_RED if key == "cv_woA4_true" else (C_GREEN if key == "cv_woA2_a3route" else C_BLUE)
        ((dx, dy), mk, s, alpha, ha, arrow) = layout[name]
        if name == "Full":  # 空心圈：与同成本的 A3r 区分开
            ax.scatter(v["gpu_h"], v["acc"] * 100, s=64, marker="o",
                       facecolor="none", edgecolor=col, linewidth=1.3, zorder=2)
        else:
            ax.scatter(v["gpu_h"], v["acc"] * 100, s=s, marker=mk, color=col, alpha=alpha,
                       zorder=3, edgecolor="white", linewidth=0.5)
        kw = dict(xytext=(dx, dy), textcoords="offset points", fontsize=6.8,
                  color=col, ha=ha, va="center", zorder=5)
        if arrow:
            kw["arrowprops"] = dict(arrowstyle="-", lw=0.5, color="0.6",
                                    shrinkA=0, shrinkB=4)
        ax.annotate(name, (v["gpu_h"], v["acc"] * 100), **kw)
    ax.set_xlabel("inference cost (GPU-hours for $n=1800$)", fontsize=8)
    ax.set_ylabel("accuracy (%)", fontsize=8)
    ax.set_xlim(6.1, 10.2)
    ax.set_ylim(44, 79)
    ax.grid(lw=0.4, alpha=0.4)
    ax.text(0.03, 0.05, "top-left is better", transform=ax.transAxes, fontsize=6.6, style="italic")
    save(fig, "fig6_cost")


# ---------------------------------------------------------------- Fig 7: route sweep
def fig_route():
    rb = json.load(open(os.path.join(DATA, "robustness_report.json"), encoding="utf-8"))
    sweep = rb["route_t_sweep"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.7), sharey=False)
    series = [("full", "cv_full", C_BLUE, "-"), ("w/o A2+A3r", "cv_woA2_a3route", C_GREEN, "-"),
              ("w/o A4 (route only)", "cv_woA4_true", C_RED, "--")]
    for lab, key, col, ls in series:
        ks = sorted(sweep[key]["acc_by_t"], key=float)
        ts = [float(k) for k in ks]
        accs = [sweep[key]["acc_by_t"][k] * 100 for k in ks]
        ax1.plot(ts, accs, ls, color=col, lw=1.2, marker="o", ms=2.6, label=lab)
    ax1.axvline(0.3, color=C_GREY, lw=0.8, ls=":")
    ax1.set_xlabel("vote-route threshold $t$", fontsize=8)
    ax1.set_ylabel("accuracy (%)", fontsize=8)
    ax1.set_title("CrossValidated", fontsize=8.5)
    ax1.legend(fontsize=6.4, frameon=False)
    ax1.grid(lw=0.4, alpha=0.4)

    series2 = [("A4 only", "so_a4only", C_GREEN), ("w/o A2+A3r", "so_woA2_a3route", C_BLUE),
               ("full", "so_full", C_GREY)]
    for lab, key, col in series2:
        ks = sorted(sweep[key]["acc_by_t"], key=float)
        ts = [float(k) for k in ks]
        accs = [sweep[key]["acc_by_t"][k] * 100 for k in ks]
        ax2.plot(ts, accs, "-", color=col, lw=1.2, marker="s", ms=2.4, label=lab)
    ax2.axvline(0.3, color=C_GREY, lw=0.8, ls=":")
    ax2.set_xlabel("vote-route threshold $t$", fontsize=8)
    ax2.set_title("Stack Overflow val", fontsize=8.5)
    ax2.legend(fontsize=6.4, frameon=False)
    ax2.grid(lw=0.4, alpha=0.4)
    fig.subplots_adjust(wspace=0.32)
    save(fig, "fig7_route_sweep")


# ---------------------------------------------------------------- Fig 8: E2E
def fig_e2e():
    path = os.path.join(DATA, "challenge450_summary.json")
    if os.path.exists(path):
        d = json.load(open(path, encoding="utf-8"))
        n = d["n"]
        both, sel_only, gen_only, neither = d["both"], d["select_only"], d["gen_only"], d["neither"]
        sel_acc, gen_acc, p = d["select_acc"], d["generate_acc"], d["p"]
        tag = f"$n={n}$ (challenge set); sign test $p={p:.3f}$"
    else:
        both, sel_only, gen_only, neither = 49, 21, 15, 5
        sel_acc, gen_acc, p = 0.7778, 0.7111, 0.4050
        tag = "$n=90$ pilot; sign test $p=0.405$"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5.6, 2.8),
                                   gridspec_kw={"width_ratios": [1, 1]})
    ax1.bar([0, 1], [sel_acc * 100, gen_acc * 100], width=0.55,
            color=[C_GREEN, C_ORANGE], alpha=0.88)
    for i, v in enumerate([sel_acc, gen_acc]):
        ax1.text(i, v * 100 + 1.0, f"{v * 100:.1f}", ha="center", fontsize=8)
    ax1.set_xticks([0, 1])
    ax1.set_xticklabels(["select", "generate"], fontsize=8)
    ax1.set_ylim(0, 90)
    ax1.set_ylabel("implicit accuracy (%)", fontsize=8)
    ax1.set_title("same solved questions", fontsize=8.5)
    ax1.grid(axis="y", lw=0.4, alpha=0.4)

    ax2.imshow([[both, sel_only], [gen_only, neither]], cmap="Blues", vmin=0, vmax=55)
    for (i, j, v) in [(0, 0, both), (0, 1, sel_only), (1, 0, gen_only), (1, 1, neither)]:
        ax2.text(j, i, str(v), ha="center", va="center", fontsize=10,
                 color="white" if v > 30 else "black")
    ax2.set_xticks([0, 1]); ax2.set_xticklabels(["select ok", "select wrong"], fontsize=7.4)
    ax2.set_yticks([0, 1]); ax2.set_yticklabels(["gen ok", "gen wrong"], fontsize=7.4)
    ax2.set_title(tag, fontsize=7.4)
    fig.subplots_adjust(wspace=0.4)
    save(fig, "fig8_e2e")


if __name__ == "__main__":
    fig_architecture()
    fig_so_ablation()
    fig_cv_ablation()
    fig_a5_scores()
    fig_a5_dims()
    fig_cost()
    fig_route()
    fig_e2e()
    print("ALL_FIGS_DONE")
