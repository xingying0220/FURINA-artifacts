#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""快速配对分析：permuted（全量）vs orig（子集），同题配对 McNemar"""
import json
import argparse
import math


def load(path):
    recs = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except Exception:
                continue
            if r.get("status") != "ok":
                continue
            recs[int(r["QuestionId"])] = r
    return recs


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--perm", required=True)
    ap.add_argument("--orig", required=True)
    a = ap.parse_args()
    P, O = load(a.perm), load(a.orig)
    qids = sorted(set(P) & set(O))
    n = len(qids)
    cp = sum(1 for q in qids if P[q].get("correct"))
    co = sum(1 for q in qids if O[q].get("correct"))
    b = sum(1 for q in qids if P[q].get("correct") and not O[q].get("correct"))
    c = sum(1 for q in qids if not P[q].get("correct") and O[q].get("correct"))
    dp = sum(1 for q in qids if P[q].get("disputed"))
    do = sum(1 for q in qids if O[q].get("disputed"))
    try:
        from scipy.stats import binomtest
        m = b + c
        pv = binomtest(min(b, c), m, 0.5).pvalue if m else 1.0
    except Exception:
        pv = float("nan")
    lo_p, hi_p = wilson(cp, n)
    lo_o, hi_o = wilson(co, n)
    print(f"paired n={n}")
    print(f"permuted acc = {cp}/{n} = {cp/n:.4f}  Wilson[{lo_p:.4f},{hi_p:.4f}]  disputed={dp} ({dp/n:.3f})")
    print(f"orig      acc = {co}/{n} = {co/n:.4f}  Wilson[{lo_o:.4f},{hi_o:.4f}]  disputed={do} ({do/n:.3f})")
    print(f"diff (perm-orig) = {(cp-co)/n:+.4f}")
    print(f"McNemar discordant: perm-only(b)={b}  orig-only(c)={c}  exact p={pv:.4f}")
    print(f"H1 方向: orig acc vs 全量基线 0.6416 -> {co/n-0.6416:+.4f} (子集CI半宽±{(hi_o-lo_o)/2:.4f})")
    print(f"H2 方向: permuted >= orig -> {'成立' if cp >= co else '不成立'}")


if __name__ == "__main__":
    main()
