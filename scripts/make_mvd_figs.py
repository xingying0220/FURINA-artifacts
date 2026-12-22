# -*- coding: utf-8 -*-
"""Generate MVD-style figures: code listing, two-phase overview, corpus pie."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from matplotlib.patches import (FancyBboxPatch, FancyArrowPatch, FancyArrow,
                                Rectangle, Circle, Polygon, Arc, Wedge, Ellipse)

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figs")
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.weight": "bold",
    "axes.labelweight": "bold",
    "mathtext.default": "bf",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
})

RED_BG = "#fbe9e7"
GREEN_BG = "#e8f5e9"
RED = "#b71c1c"
GREEN = "#1b5e20"
BLUE = "#33658a"
GREY = "#555555"
PANEL = "#f3f6f9"


def fig01_example():
    fig = plt.figure(figsize=(3.45, 3.15))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    # outer frame like a code listing
    ax.add_patch(Rectangle((0.8, 2.5), 98.4, 95.5, facecolor="white",
                           edgecolor="#333333", lw=0.8))

    mono = {"family": "monospace", "size": 5.15}
    line_h = 5.35
    top = 94.0
    lines = [
        (1, "Question 79456014  (Haskell, two answers)", "#111111", None, True),
        (2, "\"Make MyType usable as both a Functor", "#111111", None, False),
        (3, " and an Applicative\"", "#111111", None, False),
        (4, "", "#111111", None, False),
        (5, "ACCEPTED answer (score 7)", GREEN, None, True),
        (6, "instance Functor MyType where", "#111111", None, False),
        (7, "  fmap f (Wrap x) = Wrap (f x)", "#111111", None, False),
        (8, "instance Applicative MyType where", GREEN, GREEN_BG, False),
        (9, "  pure = Wrap", GREEN, GREEN_BG, False),
        (10, "  Wrap f <*> Wrap x = Wrap (f x)", GREEN, GREEN_BG, False),
        (11, "", "#111111", None, False),
        (12, "TOP-VOTED answer (score 9)", RED, None, True),
        (13, "instance Functor MyType where", "#111111", None, False),
        (14, "  fmap f (Wrap x) = Wrap (f x)", "#111111", None, False),
        (15, "no Applicative instance", RED, RED_BG, False),
    ]
    # diff markers drawn in the margin
    marker = {8: "+", 9: "+", 10: "+", 15: "-"}

    for i, (num, text, color, bg, bold) in enumerate(lines):
        y = top - i * line_h
        if bg is not None:
            ax.add_patch(Rectangle((12.5, y - 1.55), 86.5, line_h - 0.25,
                                   facecolor=bg, edgecolor="none"))
        ax.text(2.2, y, str(num), fontsize=4.9, color="#888888",
                va="top", family="monospace")
        prefix = marker.get(num, " ")
        ax.text(7.2, y, prefix, fontsize=6.2,
                color=GREEN if prefix == "+" else RED if prefix == "-" else "#888888",
                va="top", family="monospace", fontweight="bold")
        ax.text(12.2, y, text, color=color, va="top",
                fontweight="bold" if bold else "normal", **mono)

    fig.savefig(os.path.join(OUT, "fig01_example.pdf"))
    fig.savefig(os.path.join(OUT, "fig01_example.png"), dpi=400)
    plt.close(fig)


def icon_person(ax, cx, cy, c="#33658a"):
    ax.add_patch(Circle((cx, cy + 0.9), 0.62, fc="none", ec=c, lw=1.0))
    ax.add_patch(Arc((cx, cy - 1.9), 2.3, 2.3, theta1=25, theta2=155, lw=1.0, color=c))


def icon_checklist(ax, cx, cy, c="#33658a"):
    for i, dy in enumerate((0.9, -0.3, -1.5)):
        ax.plot([cx - 0.2, cx + 1.3], [cy + dy, cy + dy], color=c, lw=0.8)
    ax.plot([cx - 1.5, cx - 1.1, cx - 0.3], [cy + 0.75, cy + 0.35, cy + 1.25],
            color=c, lw=0.9)


def icon_scale(ax, cx, cy, c="#33658a"):
    ax.plot([cx, cx], [cy - 1.7, cy + 1.4], color=c, lw=0.9)
    ax.plot([cx - 1.4, cx + 1.4], [cy + 1.1, cy + 1.1], color=c, lw=0.9)
    for dx in (-1.4, 1.4):
        ax.plot([cx + dx, cx + dx - 0.55, cx + dx + 0.55],
                [cy + 1.05, cy - 0.5, cy - 0.5], color=c, lw=0.9)
    ax.plot([cx - 0.9, cx + 0.9], [cy - 1.7, cy - 1.7], color=c, lw=0.9)


def icon_search(ax, cx, cy, c="#33658a"):
    ax.add_patch(Circle((cx - 0.35, cy + 0.35), 0.85, fc="none", ec=c, lw=1.0))
    ax.plot([cx + 0.35, cx + 1.35], [cy - 0.4, cy - 1.4], color=c, lw=1.1)


def icon_quill(ax, cx, cy, c="#33658a"):
    ax.add_patch(Polygon([[cx - 1.2, cy - 1.4], [cx + 1.1, cy + 1.4],
                          [cx + 0.25, cy - 0.35]], closed=True, fc=c,
                         ec=c, lw=0.6, alpha=0.85))
    ax.plot([cx - 1.2, cx + 0.2], [cy - 1.4, cy - 0.4], color=c, lw=0.7)


def icon_doc(ax, cx, cy, c="#33658a"):
    ax.add_patch(Rectangle((cx - 1.0, cy - 1.5), 2.0, 2.9, fc="white", ec=c, lw=0.9))
    for i in range(3):
        ax.plot([cx - 0.6, cx + 0.6], [cy + 0.7 - 0.8 * i, cy + 0.7 - 0.8 * i],
                color=c, lw=0.6)


def icon_check(ax, cx, cy, c="#1b5e20"):
    ax.plot([cx - 1.2, cx - 0.2, cx + 1.3], [cy + 0.1, cy - 1.0, cy + 1.4],
            color=c, lw=1.6)


def agent_box(ax, x, y, w, h, title, body, icon, edge="#8fa9c0"):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle="round,pad=0.35,rounding_size=1.2",
                                fc="white", ec=edge, lw=0.8))
    icon(ax, x + 2.7, y + h - 3.5)
    ax.text(x + 5.7, y + h - 2.6, title, fontsize=5.3, fontweight="bold",
            va="top", ha="left", color="#1f2d3d")
    ax.text(x + 1.8, y + h - 7.9, body, fontsize=4.5, va="top", ha="left",
            color="#333333", linespacing=1.32)


def flow_arrow(ax, x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                 mutation_scale=7, lw=0.8, color="#3f4a56",
                                 shrinkA=0, shrinkB=0))


def icon_agent(ax, cx, cy, c="#8a94a6"):
    ax.add_patch(Circle((cx, cy + 1.0), 0.85, fc="none", ec=c, lw=0.9))
    ax.add_patch(Arc((cx, cy - 2.2), 3.0, 3.2, theta1=20, theta2=160, lw=0.9,
                     color=c))
    ax.add_patch(Rectangle((cx + 0.8, cy - 3.0), 1.8, 2.4, fc="white",
                           ec=c, lw=0.9))
    ax.plot([cx + 1.2, cx + 2.2], [cy - 1.4, cy - 1.4], color=c, lw=0.6)
    ax.plot([cx + 1.2, cx + 2.2], [cy - 2.0, cy - 2.0], color=c, lw=0.6)


def icon_gavel(ax, cx, cy, c="#333333"):
    ax.add_patch(Rectangle((cx - 1.5, cy + 0.3), 3.0, 1.3, angle=40,
                           fc=c, ec=c, lw=0.4))
    ax.plot([cx - 0.5, cx + 1.0], [cy - 0.3, cy - 1.9], color=c, lw=1.4)
    ax.plot([cx - 2.2, cx + 0.2], [cy - 2.3, cy - 2.3], color=c, lw=1.2)


def icon_doc_small(ax, cx, cy, c="#8a94a6"):
    ax.add_patch(Rectangle((cx - 0.7, cy - 1.0), 1.4, 2.0, fc="white", ec=c,
                           lw=0.7))
    for i in range(2):
        ax.plot([cx - 0.35, cx + 0.35], [cy + 0.2 - 0.5 * i, cy + 0.2 - 0.5 * i],
                color=c, lw=0.5)


def fig03_overview():
    fig = plt.figure(figsize=(7.0, 2.39))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(33.4, 98.6)
    ax.axis("off")

    BLUE = "#2f6fa8"
    PURP = "#6b46c1"
    ORAN = "#c05621"
    GREN = "#2f7d4f"
    TEAL = "#0f766e"
    INK = "#2d3748"
    GREY = "#4a5568"
    SOFT = "#718096"
    BORDER = "#c7d0da"
    FILL = {BLUE: "#e8f1fa", PURP: "#efe9f9", ORAN: "#fdeadf",
            GREN: "#e6f2e9", TEAL: "#e3f1f0", INK: "#eceff3",
            GREY: "#eef1f4"}
    to_rgba = mcolors.to_rgba
    FEED = "#8a94a6"
    DASH = (0, (2.4, 1.6))

    # text sizes: the figure now carries no subsection tags, so the remaining
    # labels can be set larger
    FS_IO, FS_NAME, FS_TAG = 5.1, 5.4, 5.8
    FS_HEAD, FS_SIDE = 11.4, 6.0

    from matplotlib.textpath import TextPath
    from matplotlib.font_manager import FontProperties
    _FP = FontProperties(family="serif")
    _U = 100.0 / (7.0 * 72.0)          # points -> axis units

    def tw(s, fs=4.6):
        return TextPath((0, 0), s, size=fs, prop=_FP).get_extents().width * _U

    # ---------------- shared geometry --------------------------------------
    BX, BW = 29.8, 69.7                 # mode area
    CARD_X = (51.6, 67.0, 0.0, 0.0)
    CARD_W, STEP_H, BAND_H = 13.4, 26.0, 43.0
    SEL_Y0, GEN_Y0 = 26.0, 64.0
    ARROW_Y = {SEL_Y0: SEL_Y0 + 17.4, GEN_Y0: GEN_Y0 + 17.4}

    # ---------------- primitives -------------------------------------------
    def frame(x, y, w, h, dashed=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h,
                                    boxstyle="round,pad=0.25,rounding_size=1.6",
                                    fc="#fcfdfe", ec=BORDER, lw=0.8, zorder=0.5,
                                    ls=(0, (3.2, 1.9)) if dashed else "solid"))

    def io_card(x, y, w, h, lab, txt, c):
        ax.add_patch(FancyBboxPatch((x, y), w, h,
                                    boxstyle="round,pad=0.02,rounding_size=0.6",
                                    fc="white", ec=to_rgba(c, 0.45), lw=0.6,
                                    zorder=3))
        ax.text(x + 0.35, y + h / 2, lab, fontsize=FS_IO, ha="left",
                va="center", color=c, fontweight="bold", zorder=4)
        ax.text(x + 0.35 + tw("out", FS_IO) + 0.7, y + h / 2, txt,
                fontsize=FS_IO, ha="left", va="center", color=INK, zorder=4)

    def agent_icon(cx, cy, tw_, th_, c, kind="person"):
        ax.add_patch(FancyBboxPatch((cx - tw_ / 2, cy - th_ / 2), tw_, th_,
                                    boxstyle="round,pad=0.04,rounding_size=0.5",
                                    fc="white", ec=to_rgba(c, 0.8), lw=0.6,
                                    zorder=4))
        fc = to_rgba(c, 0.9)
        s = tw_ if kind in ("search", "hammer") else tw_ * 1.3
        if kind == "search":
            ax.add_patch(Circle((cx - 0.06 * s, cy + 0.26 * s), 0.28 * s,
                                fc="none", ec=fc, lw=1.1, zorder=5))
            ax.plot([cx + 0.15 * s, cx + 0.40 * s],
                    [cy + 0.02 * s, cy - 0.26 * s], color=fc, lw=1.7,
                    solid_capstyle="round", zorder=5)
        elif kind == "hammer":
            # gavel: tilted rounded head bar with a handle leaning down-left
            ax.plot([cx - 0.115 * s, cx + 0.115 * s],
                    [cy + 0.405 * s, cy + 0.345 * s],
                    color=fc, lw=3.0, solid_capstyle="round", zorder=5)
            ax.plot([cx + 0.06 * s, cx - 0.14 * s],
                    [cy + 0.28 * s, cy - 0.56 * s],
                    color=fc, lw=2.0, solid_capstyle="round", zorder=5)
        else:
            hh = th_ / 2
            # x and y axis units are not isometric (5.04 vs 2.64 pt per unit),
            # so the head needs an aspect correction to read as a circle
            rx = 0.17 * tw_
            ax.add_patch(Ellipse((cx, cy + 0.36 * hh), 2 * rx, 2 * rx * 1.91,
                                 fc=fc, ec="white", lw=0.7, zorder=5))
            t = np.linspace(0, np.pi, 40)
            ry = 0.34 * tw_
            xs = np.concatenate([cx + ry * np.cos(t), [cx - ry]])
            ys = np.concatenate([cy - 0.80 * hh + 1.55 * np.sin(t),
                                 [cy - 0.80 * hh]])
            ax.add_patch(Polygon(np.column_stack([xs, ys]), closed=True, fc=fc,
                                 ec="none", zorder=5))

    def step(x, y, w, h, num, name, tag, c, io, icon=None):
        ax.add_patch(FancyBboxPatch((x, y), w, h,
                                    boxstyle="round,pad=0.2,rounding_size=1.0",
                                    fc=FILL[c], ec=to_rgba(c, 0.95), lw=0.9,
                                    zorder=2))
        if icon:
            agent_icon(x + w - 2.15, y + h - 3.9, 3.2, 5.2, c, icon)
        ax.text(x + 1.0, y + h - 2.7, "Step " + str(num) + ": " + name,
                fontsize=FS_NAME, ha="left", va="center", color=c,
                fontweight="bold", zorder=4)
        ax.text(x + 1.1, y + h - 5.8, tag, fontsize=FS_TAG, ha="left",
                va="center", color=c, fontweight="bold", zorder=4)
        wio = 0.7 + tw("out", FS_IO) + 0.7 + max(tw(io[0], FS_IO),
                                                 tw(io[1], FS_IO)) + 0.5
        wio = min(wio, w - 0.6)
        xio = x + (w - wio) / 2
        io_card(xio, y + 7.2, wio, 4.2, "in", io[0], c)
        io_card(xio, y + 2.2, wio, 4.2, "out", io[1], c)

    def harrow(x1, x2, y, label=None):
        ax.add_patch(FancyArrowPatch((x1, y), (x2, y), arrowstyle="-|>",
                                     mutation_scale=7, lw=1.1, color=INK,
                                     shrinkA=0, shrinkB=0, zorder=3))
        if label:
            ax.text((x1 + x2) / 2, y + 2.6, label, fontsize=5.0, ha="center",
                    va="center", color=GREY, style="italic", zorder=5)

    def varrow(x, ytop, ybot):
        ax.add_patch(FancyArrowPatch((x, ytop), (x, ybot), arrowstyle="-|>",
                                     mutation_scale=7, lw=1.1, color=INK,
                                     shrinkA=0, shrinkB=0, zorder=3))

    def dashed_feed(x0, y0, xc, ys, tip):
        ax.plot([x0, xc], [y0, y0], color=FEED, lw=0.9, ls=DASH, zorder=1.5)
        ax.plot([xc, xc], [y0, ys[0]], color=FEED, lw=0.9, ls=DASH, zorder=1.5)
        ax.plot([xc, xc], [y0, ys[1]], color=FEED, lw=0.9, ls=DASH, zorder=1.5)
        for ye in ys:
            ax.add_patch(FancyArrowPatch((xc, ye), (tip, ye),
                                         arrowstyle="-|>", mutation_scale=5,
                                         lw=0.9, color=FEED, ls=DASH,
                                         shrinkA=0, shrinkB=0, zorder=1.5))

    # ---------------- icons ------------------------------------------------
    def ic_pile(ax, cx, cy, c):
        for i in range(3):
            ax.add_patch(FancyBboxPatch((cx - 1.9 + 0.35 * i,
                                         cy - 2.3 + 1.25 * i), 3.4, 1.45,
                                        boxstyle="round,pad=0.05,rounding_size=0.3",
                                        fc="white", ec=c, lw=0.7, zorder=3))

    def ic_person(ax, cx, cy, c):
        ax.add_patch(Circle((cx - 0.9, cy + 2.0), 0.85, fc="white", ec=c,
                            lw=0.9, zorder=3))
        tt = np.linspace(0, np.pi, 40)
        ax.add_patch(Polygon([(cx - 0.9 + 2.3 * np.cos(a),
                               cy - 0.7 + 1.7 * np.sin(a)) for a in tt],
                             closed=True, fc=c, ec=c, lw=0.2, zorder=3))
        ax.add_patch(FancyBboxPatch((cx + 1.4, cy - 3.2), 1.9, 2.0,
                                    boxstyle="round,pad=0.04,rounding_size=0.25",
                                    fc="white", ec=c, lw=0.6, zorder=3))
        for i in range(2):
            ax.plot([cx + 1.65, cx + 3.05], [cy - 1.8 - 0.6 * i] * 2,
                    color=c, lw=0.45, zorder=3)

    def ic_lens(ax, cx, cy, c):
        ax.add_patch(Circle((cx - 0.5, cy + 1.1), 1.5, fc="white", ec=c,
                            lw=1.1, zorder=3))
        ax.plot([cx + 0.55, cx + 2.3], [cy - 0.1, cy - 2.5], color=c, lw=1.7,
                solid_capstyle="round", zorder=3)

    def ic_judges(ax, cx, cy, c):
        for dx, dy in ((-2.3, 0.0), (0.0, 1.1), (2.3, 0.0)):
            tt = np.linspace(0, np.pi, 28)
            ax.add_patch(Polygon([(cx + dx + 1.15 * np.cos(a),
                                   cy + 1.3 + dy + 0.85 * np.sin(a)) for a in tt],
                                 closed=True, fc=c, ec=c, lw=0.2, zorder=3))
            ax.add_patch(Circle((cx + dx, cy + 2.6 + dy), 0.62, fc="white",
                                ec=c, lw=0.7, zorder=4))

    def ic_check(ax, cx, cy, c):
        ax.add_patch(FancyBboxPatch((cx - 2.7, cy - 2.7), 5.4, 5.4,
                                    boxstyle="round,pad=0.05,rounding_size=0.7",
                                    fc="white", ec=c, lw=0.85, zorder=3))
        ax.plot([cx - 1.7, cx - 0.35, cx + 1.85],
                [cy + 0.15, cy - 1.3, cy + 1.7],
                color=c, lw=2.0, zorder=3)

    def ic_score(ax, cx, cy, c):
        ax.add_patch(FancyBboxPatch((cx - 2.7, cy - 2.7), 5.4, 5.4,
                                    boxstyle="round,pad=0.05,rounding_size=0.7",
                                    fc="white", ec=c, lw=0.85, zorder=3))
        ax.text(cx, cy + 1.55, "1--10", fontsize=5.6, ha="center", va="center",
                color=c, zorder=4)
        for i, hh in enumerate((0.85, 1.6, 1.15)):
            ax.add_patch(Rectangle((cx - 1.6 + 1.15 * i, cy - 2.15), 0.85, hh,
                                   fc=c, ec="none", zorder=3))

    # ---------------- data-construction parts ------------------------------
    def split_card(x, y, w, h, head, num, c=GREY):
        ax.add_patch(FancyBboxPatch((x, y), w, h,
                                    boxstyle="round,pad=0.04,rounding_size=0.45",
                                    fc="white", ec=to_rgba(c, 0.55), lw=0.6,
                                    zorder=2))
        if num is None:
            ax.text(x + w / 2, y + h / 2, head, fontsize=6.3, ha="center",
                    va="center", color=INK, zorder=4)
        else:
            ax.text(x + w / 2, y + h - 1.4, head, fontsize=6.0, ha="center",
                    va="center", color=SOFT, zorder=4)
            ax.text(x + w / 2, y + 1.6, num, fontsize=7.4, ha="center",
                    va="center", color=INK, fontweight="bold", zorder=4)

    def data_group(x, y, w, h, lines, chips):
        ax.add_patch(FancyBboxPatch((x, y), w, h,
                                    boxstyle="round,pad=0.12,rounding_size=0.8",
                                    fc="white", ec=to_rgba(GREY, 0.5), lw=0.7,
                                    zorder=2))
        for i, s in enumerate(lines):
            ax.text(x + w / 2, y + h - 2.6 - 2.2 * i, s, fontsize=7.6,
                    ha="center", va="center", color=INK, zorder=4)
        n = len(chips)
        ch = 5.6 if n and chips[0][1] is not None else 3.8
        gap = 0.8
        cw = (w - 2.0 - gap * (n - 1)) / n
        for i, (head, num) in enumerate(chips):
            split_card(x + 1.0 + i * (cw + gap), y + 1.0, cw, ch, head, num)

    def small_box(x, y, w, h, lines, ec="#8a94a6", fc="white", fs=6.7,
                  bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h,
                                    boxstyle="round,pad=0.12,rounding_size=0.7",
                                    fc=fc, ec=ec, lw=0.75, zorder=2))
        n = len(lines)
        for i, s in enumerate(lines):
            ax.text(x + w / 2, y + h / 2 + 1.5 * (n - 1 - 2 * i), s,
                    fontsize=fs, ha="center", va="center", color=INK,
                    fontweight="bold", zorder=4)

    # ---------------- row header -------------------------------------------
    def row_head(x0, ytitle, title):
        ax.text(x0, ytitle, title, fontsize=FS_HEAD, fontweight="bold",
                ha="left", va="center", color="#111111", zorder=4)

    # ---------------- shared front end (centre) -----------------------------
    step(30.0, 71.4, 13.4, 19.9, 2, "Retrieval", "BGE-M3", PURP,
         ("profile + post pool", "top-3 cases"), icon="search")
    step(30.0, 45.5, 13.4, 19.9, 1, "Profiling", "A1", BLUE,
         ("question + tags", "profile text"), icon="person")
    varrow(36.7, 65.9, 71.2)

    # ---------------- Answer Selection (top row) ---------------------------
    row_head(48.0, 95.8, "Answer Selection")
    smid = 82.1
    step(48.0, 71.4, 13.4, 19.9, 3, "Critique", "A2", ORAN,
         ("question + candidate", "note per candidate"), icon="person")
    step(65.0, 71.4, 13.4, 19.9, 4, "Arbiter", "A3", GREN,
         ("notes + critic votes", "released order"), icon="person")
    harrow(61.6, 64.9, smid)
    harrow(78.6, 82.5, smid)
    ic_check(ax, 85.6, smid + 1.4, GREN)
    for i, s in enumerate(["Released", "order"]):
        ax.text(85.6, smid - 4.3 - 1.7 * i, s, fontsize=FS_SIDE, ha="center",
                va="center", color=GREY, style="italic", zorder=4)
    harrow(43.4, 47.9, 85.0, "$\\geq$2")

    # ---------------- Answer Generation (bottom row) -----------------------
    gmid = 56.2
    step(48.0, 45.5, 13.4, 19.9, 3, "Drafting", "A4", TEAL,
         ("profile + top-3 cases", "draft answer"), icon="person")
    step(65.0, 45.5, 13.4, 19.9, 4, "Judging", "3 teachers", INK,
         ("draft + question", "score 1--10"), icon="hammer")
    harrow(61.6, 64.9, gmid)
    harrow(78.6, 82.5, gmid)
    ic_score(ax, 85.6, gmid + 1.4, INK)
    for i, s in enumerate(["Score", "1--10"]):
        ax.text(85.6, gmid - 4.3 - 1.7 * i, s, fontsize=FS_SIDE, ha="center",
                va="center", color=GREY, style="italic", zorder=4)
    ax.plot([43.4, 45.2], [77.0, 77.0], color=INK, lw=1.1, zorder=3)
    ax.plot([45.2, 45.2], [77.0, gmid], color=INK, lw=1.1, zorder=3)
    harrow(45.2, 47.9, gmid, "$=0$")
    row_head(48.0, 42.6, "Answer Generation")

    # ---------------- Data Construction (left column) ----------------------
    ax.text(1.6, 96.2, "Data Construction", fontsize=FS_HEAD,
            fontweight="bold", ha="left", va="center", color="#111111",
            zorder=4)

    data_group(1.6, 79.6, 24.9, 12.6,
               ["Stack Overflow two-year dump", "(207,740 questions)"],
               [("questions", None), ("answers", None), ("votes", None)])
    varrow(14.0, 79.6, 72.4)
    ax.text(15.6, 77.4, "$\\geq$2 candidates +", fontsize=6.0, ha="left",
            va="center", color=INK, zorder=4)
    ax.text(15.6, 75.1, "accepted answer", fontsize=6.0, ha="left",
            va="center", color=INK, zorder=4)
    data_group(1.6, 61.8, 24.9, 10.6,
               ["18,586 benchmark questions"],
               [("train", "14,868"), ("val", "1,858"), ("test", "1,860")])
    varrow(14.0, 61.8, 59.0)
    data_group(1.6, 48.4, 24.9, 10.6,
               ["CrossValidated snapshot"],
               [("raw", "47,505"), ("test", "1,800")])
    varrow(14.0, 48.4, 46.2)
    ax.add_patch(FancyBboxPatch((1.6, 34.0), 24.9, 12.0,
                                boxstyle="round,pad=0.1,rounding_size=0.8",
                                fc="white", ec=BLUE, lw=0.8, zorder=2))
    ax.text(14.05, 43.4, "Teacher trajectories", fontsize=7.2, ha="center",
            va="center", color=INK, zorder=4)
    ax.text(14.05, 40.1, "DeepSeek-Flash, 61.5% kept", fontsize=6.3,
            ha="center", va="center", color=INK, zorder=4)
    ax.text(14.05, 37.1, "$\\rightarrow$ A1--A4 LoRA adapters", fontsize=6.3,
            ha="center", va="center", color=SOFT, style="italic", zorder=4)

    # benchmark set -> pipeline, teacher trajectories -> profiler
    ax.plot([26.5, 28.2], [70.0, 70.0], color=INK, lw=1.1, zorder=3)
    ax.plot([28.2, 28.2], [70.0, 76.0], color=INK, lw=1.1, zorder=3)
    harrow(28.2, 29.8, 76.0)
    ax.plot([26.5, 36.7], [42.0, 42.0], color=INK, lw=1.1, zorder=3)
    varrow(36.7, 42.0, 45.3)

    # ---------------- legend (one row at the bottom) ------------------------
    for i, (c, txt) in enumerate([(BLUE, "A1 profiler"), (PURP, "retrieval"),
                                  (ORAN, "A2 critic"), (GREN, "A3 arbiter"),
                                  (TEAL, "A4 writer"), (INK, "teacher judge")]):
        x0 = 27.5 + 12.0 * i
        ax.add_patch(Rectangle((x0, 34.9), 2.2, 2.2, fc=FILL[c], ec=c,
                               lw=0.8, zorder=3))
        ax.text(x0 + 3.1, 36.0, txt, fontsize=5.9, ha="left", va="center",
                color=INK, zorder=4)

    # ---------------- frame -------------------------------------------------

    fig.savefig(os.path.join(OUT, "fig03_overview.pdf"))
    fig.savefig(os.path.join(OUT, "fig03_overview.png"), dpi=400)
    fig.savefig(os.path.join(OUT, "fig03_overview.svg"))
    plt.close(fig)


def fig07_so_ablation():
    """Stack Overflow deletion grid (Table 6 numbers)."""
    c_blue, c_red, c_green, c_grey = "#2b5d8a", "#b03a2e", "#2e7d5b", "#8a8a8a"
    rows = [
        ("DeepSeek-Flash", 0.6399, c_grey),
        ("Votes (top-voted)", 0.6749, c_grey),
        ("full (5 agents)", 0.7115, c_blue),
        ("woA1", 0.7115, c_blue),
        ("woExam", 0.7228, c_blue),
        ("woA2", 0.7126, c_blue),
        ("woRET", 0.7137, c_blue),
        ("woA3", 0.6652, c_red),
        ("a3only", 0.7260, c_green),
        ("woExam+a2route", 0.7255, c_green),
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
    ax.axvline(0.6749, color=c_grey, lw=0.8, ls=":")
    ax.axvline(0.7115, color=c_blue, lw=0.8, ls=":")
    ax.set_ylim(-0.7, 9.9)
    ax.grid(axis="x", lw=0.4, alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.savefig(os.path.join(OUT, "fig07_so_ablation.pdf"), bbox_inches="tight",
                pad_inches=0.02)
    fig.savefig(os.path.join(OUT, "fig07_so_ablation.png"), dpi=400,
                bbox_inches="tight", pad_inches=0.02)
    fig.savefig(os.path.join(OUT, "fig07_so_ablation.svg"),
                bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def fig02_corpus():
    fig = plt.figure(figsize=(3.45, 2.30))
    ax = fig.add_axes([0.0, 0.02, 0.66, 0.96])
    sizes = [56.0, 9.0, 9.8, 25.2]
    labels = ["Single answer\n56.0%", "Several answers,\naccepted present 9.0%",
              "No consensus\n9.8%", "No answer\n25.2%"]
    colors = ["#4e79a7", "#59a14f", "#f28e2b", "#e15759"]
    wedges, _ = ax.pie(
        sizes, colors=colors, startangle=90, counterclock=False,
        radius=1.0, wedgeprops=dict(edgecolor="white", linewidth=1.0))
    ax.set_aspect("equal")
    ax.axis("off")
    ax.legend(wedges, labels, loc="center left", bbox_to_anchor=(1.0, 0.5),
              frameon=False, handlelength=0.9, handleheight=0.8,
              labelspacing=0.75, borderaxespad=0.0,
              prop={"size": 7.2, "family": "serif", "weight": "bold"})
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    fig.savefig(os.path.join(OUT, "fig02_corpus.pdf"), bbox_inches="tight",
                pad_inches=0.02)
    fig.savefig(os.path.join(OUT, "fig02_corpus.png"), dpi=400,
                bbox_inches="tight", pad_inches=0.02)
    fig.savefig(os.path.join(OUT, "fig02_corpus.svg"),
                bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def fig05_e2e_grid():
    """Both branches on the same 450 CrossValidated questions (Figure 5)."""
    dark, light = "#08306b", "#4a97c9"
    cells = [[(236, dark), (87, dark)], [(94, dark), (33, light)]]
    keep = (matplotlib.rcParams["mathtext.default"], matplotlib.rcParams["font.weight"])
    matplotlib.rcParams["mathtext.default"] = "it"
    matplotlib.rcParams["font.weight"] = "normal"
    fig, ax = plt.subplots(figsize=(3.0, 2.815))
    for r, row in enumerate(cells):
        for c, (val, col) in enumerate(row):
            ax.add_patch(Rectangle((c - 0.5, 1 - r - 0.5), 1, 1,
                                   facecolor=col, edgecolor="none"))
            ax.text(c, 1 - r, str(val), ha="center", va="center",
                    color="white", fontsize=13.5, fontweight="normal")
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylim(-0.5, 1.5)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["select ok", "select wrong"],
                       fontsize=8.8, fontweight="normal")
    ax.set_yticks([1, 0])
    ax.set_yticklabels(["gen ok", "gen wrong"],
                       fontsize=8.8, fontweight="normal")
    ax.tick_params(length=4.5, width=1.3, pad=6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_linewidth(1.5)
    ax.set_title(r"$n = 450$ (challenge set), sign test $p = 0.656$",
                 fontsize=8.8, fontweight="normal", pad=7)
    fig.subplots_adjust(left=0.235, right=0.96, top=0.90, bottom=0.126)
    fig.savefig(os.path.join(OUT, "fig05_e2e_grid.pdf"))
    fig.savefig(os.path.join(OUT, "fig05_e2e_grid.png"), dpi=400)
    fig.savefig(os.path.join(OUT, "fig05_e2e_grid.svg"))
    plt.close(fig)
    matplotlib.rcParams["mathtext.default"], matplotlib.rcParams["font.weight"] = keep


if __name__ == "__main__":
    fig01_example()
    fig02_corpus()
    fig03_overview()
    fig05_e2e_grid()
    fig07_so_ablation()
    print("written to", OUT)
