# -*- coding: utf-8 -*-
"""a2probe McNemar 配对（只打印）。"""
import json
from scipy.stats import binomtest

ABL = "/root/autodl-tmp/ablation"


def load(p):
    out = {}
    for line in open(p, encoding="utf-8"):
        rec = json.loads(line)
        if "student_top_letter" in rec and rec.get("gold_letter"):
            out[int(rec["QuestionId"])] = rec
    return out


def mc(da, db, name):
    qids = sorted(set(da) & set(db))
    n01 = n10 = 0
    for q in qids:
        a = da[q]["student_top_letter"] == da[q]["gold_letter"]
        b = db[q]["student_top_letter"] == db[q]["gold_letter"]
        if a and not b:
            n01 += 1
        elif b and not a:
            n10 += 1
    n = n01 + n10
    p = 1.0 if n == 0 else binomtest(min(n01, n10), n, 0.5).pvalue
    acca = sum(da[q]["student_top_letter"] == da[q]["gold_letter"] for q in qids) / len(qids)
    accb = sum(db[q]["student_top_letter"] == db[q]["gold_letter"] for q in qids) / len(qids)
    print(f"{name:26s} {acca:.4f} vs {accb:.4f}  +{n01}/-{n10}  p={p:.3e}")


pr = load(f"{ABL}/student_a2probe.jsonl")
mc(pr, load(f"{ABL}/student_full_single.jsonl"), "probe vs full_single")
mc(pr, load(f"{ABL}/student_woA2.jsonl"), "probe vs woA2")
mc(pr, load(f"{ABL}/student_woA2_a3route.jsonl"), "probe vs woA2_a3route")
mc(pr, load(f"{ABL}/student_a2guard.jsonl"), "probe vs a2guard")
mc(pr, load(f"{ABL}/student_a4only.jsonl"), "probe vs a4only")
