# -*- coding: utf-8 -*-
"""a4only McNemar 配对（纯 CPU，只打印，不写文件）。"""
import json

ABL = "/root/autodl-tmp/ablation"


def load(p):
    out = {}
    for line in open(p, encoding="utf-8"):
        rec = json.loads(line)
        if "student_top_letter" in rec and rec.get("gold_letter"):
            qid = int(rec["QuestionId"])
            out[qid] = rec
    return out


def mcnemar(n01, n10):
    from scipy.stats import binomtest
    n = n01 + n10
    if n == 0:
        return 1.0
    return binomtest(min(n01, n10), n, 0.5).pvalue


def report(name, da, db, keyb=None):
    if keyb is None:
        keya = lambda r: r["student_top_letter"] == r["gold_letter"]
        keyb = keya
    else:
        keya = lambda r: r["student_top_letter"] == r["gold_letter"]
    qids = sorted(set(da) & set(db))
    n01 = n10 = 0
    for q in qids:
        a = keya(da[q])
        b = keyb(db[q])
        if a and not b:
            n01 += 1
        elif b and not a:
            n10 += 1
    acca = sum(keya(da[q]) for q in qids) / len(qids)
    accb = sum(keyb(db[q]) for q in qids) / len(qids)
    p = mcnemar(n01, n10)
    print(f"{name:24s} n={len(qids)}  acc={acca:.4f} vs {accb:.4f}  "
          f"+{n01}/-{n10}  p={p:.3e}")


a4 = load(f"{ABL}/student_a4only.jsonl")
full = load(f"{ABL}/student_full_single.jsonl")
woa2 = load(f"{ABL}/student_woA2.jsonl")
wor = load(f"{ABL}/student_woA2_a3route.jsonl")

report("a4only vs full_single", a4, full)
report("a4only vs woA2", a4, woa2)
report("a4only vs woA2_a3route", a4, wor)
report("a4only vs votes", a4, a4,
       keyb=lambda r: r.get("vote_top_letter") == r["gold_letter"])
