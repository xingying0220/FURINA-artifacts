#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""CV a4only 统计（纯 CPU）：accuracy + 95% CI + 与 cv 各格精确 McNemar。
口径与 robustness_analysis.py 一致：correct 字段缺失/解析失败计错；
McNemar 为 discordant-only 精确二项（双侧）。
输出 paper_data/cv_a4only_report.json 并打印摘要。"""
import json, os, math, argparse


def load(path):
    rows = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            q = r.get("QuestionId", r.get("qid"))
            rows[q] = bool(r.get("correct", False))
    return rows


def acc_ci(rows):
    n = len(rows)
    k = sum(rows.values())
    p = k / n
    half = 1.96 * math.sqrt(p * (1 - p) / n)
    return p, k, n, half


def mcnemar(a, b):
    qs = set(a) & set(b)
    n10 = sum(1 for q in qs if a[q] and not b[q])
    n01 = sum(1 for q in qs if not a[q] and b[q])
    m = n10 + n01
    if m == 0:
        return n10, n01, 1.0
    from scipy.stats import binomtest
    p = float(binomtest(min(n10, n01), m, 0.5).pvalue)
    return n10, n01, p


def main():
    ap = argparse.ArgumentParser()
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    abl = os.path.join(root, "ablation")
    ap.add_argument("--a4only", default=os.path.join(abl, "student_cv_a4only.jsonl"))
    ap.add_argument("--out", default=os.path.join(root, "paper_data", "cv_a4only_report.json"))
    args = ap.parse_args()

    a4 = load(args.a4only)
    grids = {
        "full": "student_cv_full.jsonl",
        "woA2_a3route": "student_cv_woA2_a3route.jsonl",
        "a3route": "student_cv_a3route.jsonl",
        "woA2": "student_cv_woA2.jsonl",
        "woA3": "student_cv_woA3.jsonl",
        "woA1": "student_cv_woA1.jsonl",
        "woA4_true": "student_cv_woA4_true.jsonl",
    }
    rep = {"a4only": {}, "vs": {}}
    p, k, n, half = acc_ci(a4)
    rep["a4only"] = {"acc": p, "k": k, "n": n, "ci95_half": half}
    print(f"a4only: {k}/{n} = {p:.4f} (+-{half:.4f})")
    for name, fn in grids.items():
        path = os.path.join(abl, fn)
        if not os.path.exists(path):
            continue
        g = load(path)
        pg, kg, ng, _ = acc_ci(g)
        n10, n01, pv = mcnemar(a4, g)
        rep["vs"][name] = {"other_acc": pg, "n10_a4only_correct": n10,
                           "n01_other_correct": n01, "p": pv}
        print(f"vs {name:14s} acc={pg:.4f}  n10={n10:4d} n01={n01:4d}  p={pv:.2e}")
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=1)
    print("->", args.out)


if __name__ == "__main__":
    main()
