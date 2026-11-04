#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""计算人工盲评的重叠题标注者间一致性（IRR）。

题库：eval_human/blind_rating_items.jsonl（200 题）
答案：eval_human/blind_rating_key.jsonl（不要交给标注者）
清单：eval_human/blind_rating_manifest.json（overlap_items 为 20 条设计重叠题）

用法:
  python scripts/compute_irr.py eval_human/blind_zhang_batch1.json eval_human/blind_li_batch2.json

两个标注者各做一个 110 题的批次，20 题在两边都出现，且每位标注者的题目顺序
与左右位置独立随机，因此这 20 题构成天生的 IRR 样本。

指标:
  - 一致率（strict：区分 student / student+notes / tie / unclear）
  - Cohen's kappa（strict 与 direction 两套标签），附 bootstrap 95% CI
  - 若 ≥3 名标注者则另报 Fleiss' kappa
"""
import json, os, sys, random, argparse
from collections import Counter, defaultdict
from itertools import combinations

D = os.path.dirname(os.path.abspath(__file__))
E = os.path.join(D, "..", "eval_human")


def load_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+", help="导出的 blind_*.json")
    ap.add_argument("--out", default=os.path.join(E, "irr_report.json"))
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()

    key = {o["item_id"]: o for o in load_jsonl(os.path.join(E, "blind_rating_key.jsonl"))}
    manifest = json.load(open(os.path.join(E, "blind_rating_manifest.json"), encoding="utf-8"))
    designed = set(manifest.get("overlap_items", []))

    # ---- 收集判定 ----
    rows = []
    for f in a.files:
        o = json.load(open(f, encoding="utf-8"))
        for j in o["judgments"]:
            rows.append({"annotator": o["annotator"], "batch": o.get("batch"),
                         "item_id": j["item_id"], "chosen": j["chosen"]})
    print(f"[irr] {len(rows)} judgments, {len(a.files)} file(s)")

    def label(item_id, chosen):
        src = key[item_id]
        if chosen == "tie" or chosen == "unclear":
            return chosen
        if chosen not in ("option_1", "option_2"):
            return "unclear"
        return src[f"{chosen}_source"]

    def direction(lbl):
        return {"student": "student", "gold": "gold",
                "student+notes": "notes", "tie": "tie"}.get(lbl, "none")

    per_item = defaultdict(dict)
    for r in rows:
        if r["item_id"] in key:
            per_item[r["item_id"]][r["annotator"]] = label(r["item_id"], r["chosen"])

    shared = {i: v for i, v in per_item.items() if len(v) >= 2}
    pairs = defaultdict(list)
    for i, v in shared.items():
        for (x, y) in combinations(sorted(v), 2):
            pairs[(x, y)].append((v[x], v[y]))

    def cohen(ps):
        n = len(ps)
        if n < 2:
            return None, None, n
        po = sum(1 for x, y in ps if x == y) / n
        ax = Counter(x for x, _ in ps)
        ay = Counter(y for _, y in ps)
        pe = sum(ax[v] * ay[v] for v in set(ax) | set(ay)) / (n * n)
        k = 1.0 if pe == 1 else (po - pe) / (1 - pe)
        return k, po, n

    def boot_ci(ps, iters, seed=20261031):
        rnd = random.Random(seed)
        vals = []
        for _ in range(iters):
            s = [ps[rnd.randrange(len(ps))] for _ in range(len(ps))]
            k, _, _ = cohen(s)
            if k is not None:
                vals.append(k)
        if not vals:
            return None
        vals.sort()
        return [round(vals[int(0.025 * len(vals))], 4), round(vals[int(0.975 * len(vals)) - 1], 4)]

    def fleiss(items_labels, k):
        n = len(items_labels)
        if n == 0:
            return None
        cats = sorted({c for v in items_labels for c in v})
        P = []
        for v in items_labels:
            c = Counter(v)
            P.append(sum(c[x] * (c[x] - 1) for x in cats) / (k * (k - 1)))
        Pbar = sum(P) / n
        p = [sum(x in v for v in items_labels) / (n * k) for x in cats]
        Pe = sum(pi * pi for pi in p)
        return None if Pe == 1 else (Pbar - Pe) / (1 - Pe)

    rep = {"n_judgments": len(rows), "n_files": len(a.files),
           "n_designed_overlap": len(designed),
           "n_shared_items": len(shared),
           "coverage": {"missing": sorted(designed - set(shared)),
                        "extra": sorted(set(shared) - designed)},
           "rater_pairs": {}}

    for pair, ps in pairs.items():
        strict_k, strict_po, n = cohen(ps)
        dp = [(direction(x), direction(y)) for x, y in ps]
        dk, dpo, _ = cohen(dp)
        rep["rater_pairs"][" & ".join(pair)] = {
            "n_items": n,
            "strict": {"agreement": round(strict_po, 4), "kappa": round(strict_k, 4),
                       "kappa_ci95": boot_ci(ps, a.boot)},
            "direction": {"agreement": round(dpo, 4), "kappa": round(dk, 4),
                          "kappa_ci95": boot_ci(dp, a.boot)},
        }

    raters = sorted({r["annotator"] for r in rows})
    if len(raters) >= 3:
        complete = [[v[r] for r in raters] for v in per_item.values() if len(v) == len(raters)]
        if complete:
            rep["fleiss_kappa"] = round(fleiss(complete, len(raters)), 4)

    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=1, ensure_ascii=False)

    print(f"\nshared items: {len(shared)} (designed {len(designed)})")
    miss = rep["coverage"]["missing"]
    if miss:
        print(f"  MISSING overlap items: {len(miss)} -> {miss[:5]}")
    for pair, r in rep["rater_pairs"].items():
        print(f"[{pair}] n={r['n_items']} "
              f"strict: agree={r['strict']['agreement']} kappa={r['strict']['kappa']} "
              f"CI={r['strict']['kappa_ci95']} | "
              f"direction: agree={r['direction']['agreement']} kappa={r['direction']['kappa']}")
    if "fleiss_kappa" in rep:
        print(f"Fleiss kappa ({len(raters)} raters): {rep['fleiss_kappa']}")
    if len(shared) < 10:
        print("  WARNING: <10 shared items, IRR is under-powered; treat kappa as indicative.")
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
