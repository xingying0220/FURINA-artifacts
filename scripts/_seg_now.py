# -*- coding: utf-8 -*-
"""3ep 当前所有结果: tied/top 分段 acc 表"""
import json
import os

FILES = [
    ("full_single", "/root/autodl-tmp/ablation/student_full_single.jsonl"),
    ("woA1", "/root/autodl-tmp/ablation/student_woA1.jsonl"),
    ("woA2", "/root/autodl-tmp/ablation/student_woA2.jsonl"),
    ("woA3", "/root/autodl-tmp/ablation/student_woA3.jsonl"),
    ("woRET", "/root/autodl-tmp/ablation/student_woRET.jsonl"),
    ("woA4", "/root/autodl-tmp/ablation/student_woA4.jsonl"),
    ("a3route", "/root/autodl-tmp/ablation/student_a3route.jsonl"),
    ("a2guard", "/root/autodl-tmp/ablation/student_a2guard.jsonl"),
    ("woA2+a3rt", "/root/autodl-tmp/ablation/student_woA2_a3route.jsonl"),
    ("grd+a3rt", "/root/autodl-tmp/ablation/student_guard_a3route.jsonl"),
    ("a4only", "/root/autodl-tmp/ablation/student_a4only.jsonl"),
    ("a2probe", "/root/autodl-tmp/ablation/student_a2probe.jsonl"),
    ("combo_SC5", "/root/autodl-tmp/student_combo_dev_results.jsonl"),
]


def seg_of(r):
    vs = list(r["votes"].values())
    if max(vs) == 0:
        return "zero"
    return "tied" if sum(1 for v in vs if v == max(vs)) > 1 else "top"


def load(path):
    rows = []
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        if r.get("status") == "ok" and "student_top_letter" in r:
            rows.append(r)
    return rows


def acc(rows):
    return sum(1 for r in rows if r["student_top_letter"] == r["gold_letter"]) / max(len(rows), 1)


segs = ["zero", "tied", "top", "ALL"]
table = {}
for name, path in FILES:
    if not os.path.exists(path):
        continue
    rows = load(path)
    if not rows:
        continue
    table[name] = {}
    for s in segs:
        sub = rows if s == "ALL" else [r for r in rows if seg_of(r) == s]
        table[name][s] = (len(sub), acc(sub))
    # votes 列只需算一次
    if "votes" not in table:
        table["votes"] = {}
        for s in segs:
            sub = rows if s == "ALL" else [r for r in rows if seg_of(r) == s]
            table["votes"][s] = (len(sub),
                                 sum(1 for r in sub if r["vote_top_letter"] == r["gold_letter"]) / max(len(sub), 1))

names = [n for n, _ in FILES if n in table]
hdr = "| 分段 | n | votes | " + " | ".join(names) + " |"
sep = "|" + "---|" * (3 + len(names))
print(hdr)
print(sep)
for s, label in [("zero", "零票"), ("tied", "同票(并列最高)"), ("top", "唯一最高票"), ("ALL", "总 acc")]:
    n = table[names[0]][s][0]
    cells = [f"{table[nm][s][1]:.4f}" for nm in names]
    print(f"| {label} | {n} | {table['votes'][s][1]:.4f} | " + " | ".join(cells) + " |")
