#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Summarise the challenge-450 always-generate control (CPU only).

Input: a4gen/gates_challenge450.jsonl produced by eval_router_judges.py
       --mode challenge (one row per question with gen_match, s_gen,
       select_correct). Output: paper_data/challenge450_summary.json, which
       fig8_e2e and the paper read.

The judge script prints the same numbers; this script recomputes them from
the per-item file so that every reported value is traceable to a row.
"""
import argparse, json, os
from statistics import mean


def sign_p(k, m):
    """Exact two-sided binomial test for k successes in m trials at 0.5."""
    from scipy.stats import binomtest
    return float(binomtest(min(k, m - k), m, 0.5).pvalue)


def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser()
    ap.add_argument("--gates", default=os.path.join(root, "a4gen", "gates_challenge450.jsonl"))
    ap.add_argument("--out", default=os.path.join(root, "paper_data", "challenge450_summary.json"))
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.gates, encoding="utf-8") if l.strip()]
    val = [r for r in rows if r.get("gen_match") is not None and r.get("select_correct") is not None]
    n = len(val)
    both = sum(1 for r in val if r["select_correct"] and r["gen_match"])
    sel_only = sum(1 for r in val if r["select_correct"] and not r["gen_match"])
    gen_only = sum(1 for r in val if not r["select_correct"] and r["gen_match"])
    neither = n - both - sel_only - gen_only
    sel_acc = (both + sel_only) / n
    gen_acc = (both + gen_only) / n
    p = sign_p(sel_only, sel_only + gen_only)

    sg = [float(r["s_gen"]) for r in val if r.get("s_gen") is not None]
    out = {
        "n": n,
        "rows_total": len(rows),
        "both": both,
        "select_only": sel_only,
        "gen_only": gen_only,
        "neither": neither,
        "select_acc": sel_acc,
        "generate_acc": gen_acc,
        "delta": gen_acc - sel_acc,
        "p": p,
        "gate_mean": mean(sg) if sg else None,
        "gate_pass_rate": sum(1 for s in sg if s >= 6) / len(sg) if sg else None,
        "gate_n": len(sg),
        "source": os.path.basename(args.gates),
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
