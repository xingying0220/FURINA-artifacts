#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""R2: 盲评结果分析 —— 偏好率 / 符号检验 / 与 LLM judge 一致性 / 标注者间一致性。

用法:
  python analyze_blind_ratings.py eval_human/blind_zhang_batch1.json [more.json ...]

输出：
  eval_human/blind_rating_report.json
  控制台摘要：
    arm_gold   学生 vs 采纳答案（绝对质量差距）
    arm_report 单稿 vs 单稿+审查报告（复现 judge 的 −1.47，判定质量下降 vs 呈现锚定）
    与 judge：逐题一致性 + Cohen's kappa
    IRR：两批重叠题上的一致性
"""
import json, os, sys, math, itertools
from collections import Counter, defaultdict

D = os.path.dirname(os.path.abspath(__file__))
E = os.path.join(D, "..", "eval_human")


def load_key():
    k = {}
    for line in open(os.path.join(E, "blind_rating_key.jsonl"), encoding="utf-8"):
        if line.strip():
            o = json.loads(line)
            k[o["item_id"]] = o
    return k


def norm(j, key):
    """把 chosen(option_1/option_2) 映射到语义来源（student / gold / student+notes）。"""
    src = key[j["item_id"]]
    c = j["chosen"]
    if c == "option_1":
        return src["option_1_source"]
    if c == "option_2":
        return src["option_2_source"]
    return c  # tie / unclear


def binom_two_sided(k, n):
    """精确二项双侧检验（k 次成功 / n 次，p=0.5），n<=400 用整数累加。"""
    if n == 0:
        return 1.0
    from math import comb
    pk = comb(n, k) * 0.5 ** n
    lo = sum(comb(n, i) * 0.5 ** n for i in range(0, k + 1))
    hi = sum(comb(n, i) * 0.5 ** n for i in range(k, n + 1))
    return min(1.0, min(lo, hi) * 2)


def kappa(pairs):
    """两列离散标签的 Cohen's kappa。"""
    n = len(pairs)
    if n == 0:
        return None
    po = sum(1 for a, b in pairs if a == b) / n
    ea = Counter(a for a, _ in pairs)
    eb = Counter(b for _, b in pairs)
    pe = sum(ea[v] * eb[v] for v in set(ea) | set(eb)) / (n * n)
    if pe == 1:
        return 1.0
    return (po - pe) / (1 - pe)


def main():
    files = [a for a in sys.argv[1:] if a.endswith(".json")]
    if not files:
        raise SystemExit("usage: analyze_blind_ratings.py <exported json> [...]")
    key = load_key()

    allJ = []
    for f in files:
        o = json.load(open(f, encoding="utf-8"))
        for j in o["judgments"]:
            allJ.append({"annotator": o["annotator"], "batch": o["batch"],
                         "item_id": j["item_id"], "chosen": j["chosen"]})

    rep = {"files": [os.path.basename(f) for f in files], "arms": {}, "inter_rater": {},
           "vs_llm_judge": {}, "n_judgments": len(allJ)}
    by_arm = defaultdict(list)
    for j in allJ:
        if j["item_id"] in key:
            by_arm[key[j["item_id"]]["arm"]].append(j)

    from math import comb
    # ---- 臂内偏好率 ----
    for arm, js in by_arm.items():
        votes = Counter(norm(j, key) for j in js)
        if arm == "arm_gold":
            winA, loseA = votes.get("student", 0), votes.get("gold", 0)
            label = "student vs gold"
        else:
            winA, loseA = votes.get("student", 0), votes.get("student+notes", 0)
            label = "draft alone vs draft+notes"
        dec = winA + loseA
        p = binom_two_sided(min(winA, loseA), dec) if dec else 1.0
        rep["arms"][arm] = {"comparison": label, "n": len(js),
                            "left_win": winA, "right_win": loseA,
                            "tie": votes.get("tie", 0), "unclear": votes.get("unclear", 0),
                            "win_rate": round(winA / dec, 4) if dec else None,
                            "sign_test_p": p}

    # ---- 与 LLM judge 一致性（judge 用 s0_gold vs s1_single 的差） ----
    for arm, js in by_arm.items():
        pairs = []
        for j in js:
            k = key[j["item_id"]]
            s1, s2 = k.get("judge_s1_single"), k.get("judge_s0_gold") if arm == "arm_gold" else k.get("judge_s2_reports")
            if s1 is None or s2 is None:
                continue
            judge_pref = "student" if s1 > s2 else ("other" if s1 < s2 else "tie")
            human = norm(j, key)
            hp = {"student": "student", "student+notes": "other", "gold": "other"}.get(human, human)
            pairs.append((judge_pref, hp))
        if pairs:
            agree = sum(1 for a, b in pairs if a == b) / len(pairs)
            rep["vs_llm_judge"][arm] = {"n": len(pairs), "agreement": round(agree, 4),
                                       "kappa": round(kappa(pairs), 4) if kappa(pairs) is not None else None}

    # ---- 长度偏斜敏感性（arm_gold）：模型答案显著更长是否驱动了偏好 ----
    for arm, js in by_arm.items():
        if arm != "arm_gold":
            continue
        rows = []
        for j in js:
            k = key[j["item_id"]]
            vis_s = min(k["draft_chars"], 3000)  # 表单截断后的可见长度
            vis_g = min(k["gold_chars"], 3000)
            if vis_g == 0:
                continue
            rows.append((vis_s / vis_g, norm(j, key)))
        if len(rows) < 20:
            continue
        rows.sort()
        half = len(rows) // 2
        strata = {"small_len_ratio": rows[:half], "large_len_ratio": rows[half:]}
        out = {}
        for name, rs in strata.items():
            dec = [c for _, c in rs if c in ("student", "gold")]
            w = sum(1 for c in dec if c == "student")
            out[name] = {"n": len(dec), "student_win": w,
                         "win_rate": round(w / len(dec), 4) if dec else None,
                         "median_ratio": round(sorted(r for r, _ in rs)[len(rs) // 2], 2)}
        rep.setdefault("length_sensitivity", {})[arm] = out

    # ---- IRR：同一 item 被不同标注者评过 ----
    per_item = defaultdict(list)
    for j in allJ:
        per_item[j["item_id"]].append((j["annotator"], norm(j, key)))
    dup = [v for v in per_item.values() if len(v) >= 2]
    if dup:
        pairs = [(v[0][1], v[1][1]) for v in dup]
        rep["inter_rater"] = {"n_shared_items": len(dup),
                              "agreement": round(sum(1 for a, b in pairs if a == b) / len(pairs), 4),
                              "kappa": round(kappa(pairs), 4) if kappa(pairs) is not None else None}
    else:
        rep["inter_rater"] = {"n_shared_items": 0}

    out = os.path.join(E, "blind_rating_report.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=1, ensure_ascii=False)

    print(f"[blind] {len(allJ)} judgments from {len(files)} file(s) -> {out}\n")
    for arm, r in rep["arms"].items():
        print(f"{arm} ({r['comparison']}): n={r['n']} "
              f"L={r['left_win']} R={r['right_win']} tie={r['tie']} unclear={r['unclear']} "
              f"win_rate={r['win_rate']} p={r['sign_test_p']:.3g}")
    for arm, r in rep["vs_llm_judge"].items():
        print(f"vs judge {arm}: agreement={r['agreement']} kappa={r['kappa']} (n={r['n']})")
    for arm, r in rep.get("length_sensitivity", {}).items():
        for name, s in r.items():
            print(f"length {arm} {name}: n={s['n']} student_win={s['win_rate']} "
                  f"(median ratio {s['median_ratio']}x)")
    print(f"IRR: {rep['inter_rater']}")


if __name__ == "__main__":
    main()
