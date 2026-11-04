# -*- coding: utf-8 -*-
"""论文统计套件: McNemar 精确检验 + bootstrap CI + reliability diagram（纯CPU, 不占GPU）
用法: /root/autodl-tmp/envs/soup/bin/python scripts/_stats_suite.py
输出: stdout 报告 + /root/autodl-tmp/stats_suite.json + /root/autodl-tmp/fig_reliability.png
"""
import json, math, random

ABL = "/root/autodl-tmp/ablation"
STU = {
    "full":  f"{ABL}/student_full_single.jsonl",
    "woA1":  f"{ABL}/student_woA1.jsonl",
    "woA2":  f"{ABL}/student_woA2.jsonl",
    "woA3":  f"{ABL}/student_woA3.jsonl",
    "woRET": f"{ABL}/student_woRET.jsonl",
    "woA4":  f"{ABL}/student_woA4.jsonl",
}
TEA = "/root/autodl-tmp/teacher_val_trajectories.jsonl"
OUT_JSON = "/root/autodl-tmp/stats_suite.json"
OUT_FIG = "/root/autodl-tmp/fig_reliability.png"


def load_stu(p):
    d = {}
    for line in open(p, encoding="utf-8"):
        r = json.loads(line)
        # woA4 行无 status 字段; 只要有 top letter + gold 即可
        if "student_top_letter" in r and r.get("gold_letter"):
            d[int(r["QuestionId"])] = r
    return d


def load_tea(p):
    d = {}
    for line in open(p, encoding="utf-8"):
        r = json.loads(line)
        d[int(r["QuestionId"])] = r
    return d


def mcnemar(n01, n10):
    """双侧 McNemar; 优先 scipy 精确检验, 缺失时手算/正态近似"""
    n = n01 + n10
    if n == 0:
        return 1.0
    try:
        from scipy.stats import binomtest
        return binomtest(min(n01, n10), n, 0.5).pvalue
    except Exception:
        k = min(n01, n10)
        if n <= 170:
            return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / 2.0 ** n)
        z = (abs(n01 - n10) - 1) / math.sqrt(n)
        return math.erfc(z / math.sqrt(2))


def boot_ci(vals, B=10000, seed=42):
    if not vals:
        return 0.0, 0.0
    rnd = random.Random(seed)
    n = len(vals)
    accs = []
    for _ in range(B):
        s = 0
        for _ in range(n):
            s += vals[rnd.randrange(n)]
        accs.append(s / n)
    accs.sort()
    return accs[int(0.025 * B)], accs[int(0.975 * B)]


def stu_correct(r):
    return r["student_top_letter"] == r["gold_letter"]


def votes_correct(r):
    return r.get("vote_top_letter") == r["gold_letter"]


def pair_report(name, da, keya, db, keyb):
    qids = sorted(set(da) & set(db))
    n01 = n10 = 0  # n01: a对b错
    for q in qids:
        a, b = keya(da[q]), keyb(db[q])
        if a and not b:
            n01 += 1
        elif b and not a:
            n10 += 1
    acca = sum(keya(da[q]) for q in qids) / len(qids)
    accb = sum(keyb(db[q]) for q in qids) / len(qids)
    p = mcnemar(n01, n10)
    print(f"{name:26s} n={len(qids)}  acc={acca:.4f} vs {accb:.4f}  "
          f"+{n01}/-{n10}  McNemar p={p:.2e}")
    return dict(name=name, n=len(qids), acc_a=round(acca, 4), acc_b=round(accb, 4),
                n01=n01, n10=n10, p=float(f"{p:.3e}"))


def reliability(rows, tag):
    buckets = {}
    for r in rows:
        rk = r.get("a4_ranking")
        if not rk:
            continue
        top = rk[0]
        conf = max(0.0, min(1.0, float(top.get("p_best", 0.0))))
        c = 1 if top.get("candidate") == r["gold_letter"] else 0
        buckets.setdefault(min(int(conf * 10), 9), []).append((conf, c))
    print(f"\nreliability ({tag}, raw A4 pre-route): 桶 | n | mean_conf | acc")
    data, tot_dev, tot_n = [], 0.0, 0
    for b in sorted(buckets):
        v = buckets[b]
        n_b = len(v)
        mc = sum(x[0] for x in v) / n_b
        acc = sum(x[1] for x in v) / n_b
        data.append(dict(bucket=f"[{b/10:.1f},{(b+1)/10:.1f})", n=n_b,
                         mean_conf=round(mc, 4), acc=round(acc, 4)))
        tot_dev += n_b * abs(acc - mc)
        tot_n += n_b
        print(f"  [{b/10:.1f},{(b+1)/10:.1f}) | {n_b:4d} | {mc:.3f} | {acc:.4f}")
    ece = tot_dev / max(tot_n, 1)
    print(f"  ECE = {ece:.4f}  (n={tot_n})")
    return data, round(ece, 4)


def main():
    data = {}
    stu = {k: load_stu(p) for k, p in STU.items()}
    tea = load_tea(TEA)
    full = stu["full"]

    # ---- 1. 各配置 acc + bootstrap 95% CI ----
    print("=" * 72)
    print("1) 各配置 val acc + bootstrap 95% CI (B=10000)")
    print("=" * 72)
    data["acc"] = {}
    for k in ["full", "woA1", "woA2", "woA3", "woRET", "woA4"]:
        rows = stu[k]
        vals = [1.0 if stu_correct(r) else 0.0 for r in rows.values()]
        lo, hi = boot_ci(vals)
        data["acc"][k] = dict(n=len(vals), acc=round(sum(vals) / len(vals), 4),
                              ci=[round(lo, 4), round(hi, 4)])
        print(f"{k:8s} n={len(vals)}  acc={sum(vals)/len(vals):.4f}  CI95=[{lo:.4f},{hi:.4f}]")
    tv = [1.0 if votes_correct(r) else 0.0 for r in full.values()]
    lo, hi = boot_ci(tv)
    data["acc"]["votes"] = dict(n=len(tv), acc=round(sum(tv) / len(tv), 4),
                                ci=[round(lo, 4), round(hi, 4)])
    print(f"{'votes':8s} n={len(tv)}  acc={sum(tv)/len(tv):.4f}  CI95=[{lo:.4f},{hi:.4f}]")

    # teacher（gold_agreement 或直接比 teacher_top_letter）
    qids = sorted(set(full) & set(tea))
    tvals = [1.0 if tea[q].get("teacher_top_letter") == tea[q]["gold_letter"] else 0.0
             for q in qids]
    lo, hi = boot_ci(tvals)
    data["acc"]["teacher"] = dict(n=len(tvals), acc=round(sum(tvals) / len(tvals), 4),
                                  ci=[round(lo, 4), round(hi, 4)])
    print(f"{'teacher':8s} n={len(tvals)}  acc={sum(tvals)/len(tvals):.4f}  CI95=[{lo:.4f},{hi:.4f}]")

    # ---- 2. McNemar 配对检验 ----
    print()
    print("=" * 72)
    print("2) McNemar 精确配对检验 (A=前者, B=后者; +N=A对B错)")
    print("=" * 72)
    data["mcnemar"] = []
    data["mcnemar"].append(pair_report("full vs votes", full, stu_correct, full, votes_correct))
    data["mcnemar"].append(pair_report("full vs teacher", full, stu_correct, tea,
                                       lambda r: r.get("teacher_top_letter") == r["gold_letter"]))
    data["mcnemar"].append(pair_report("woA2 vs votes", stu["woA2"], stu_correct,
                                       stu["woA2"], votes_correct))
    data["mcnemar"].append(pair_report("woA2 vs teacher", stu["woA2"], stu_correct, tea,
                                       lambda r: r.get("teacher_top_letter") == r["gold_letter"]))
    data["mcnemar"].append(pair_report("woA2 vs full", stu["woA2"], stu_correct, full, stu_correct))
    data["mcnemar"].append(pair_report("woRET vs full", stu["woRET"], stu_correct, full, stu_correct))

    # ---- 3. reliability ----
    print()
    print("=" * 72)
    print("3) Reliability (p_best 校准)")
    print("=" * 72)
    data["reliability_full"], ece1 = reliability(list(full.values()), "full_single")
    data["reliability_full_ece"] = ece1
    data["reliability_woA2"], ece2 = reliability(list(stu["woA2"].values()), "woA2")
    data["reliability_woA2_ece"] = ece2

    # ---- 4. 图 ----
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(5, 4.2))
        for tag, key, ece in [("full_single", "reliability_full", ece1),
                              ("woA2", "reliability_woA2", ece2)]:
            d = data[key]
            xs = [(float(x["bucket"].split(",")[0][1:]) + 0.05) for x in d]
            ax.plot(xs, [x["acc"] for x in d], "o-", label=f"{tag} (ECE={ece:.3f})")
        ax.plot([0, 1], [0, 1], "k--", lw=0.8, label="perfect")
        ax.set_xlabel("mean predicted p_best (bucket)")
        ax.set_ylabel("accuracy")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.legend(fontsize=8)
        ax.set_title("Reliability of A4 p_best (val, pre-route)")
        fig.tight_layout()
        fig.savefig(OUT_FIG, dpi=300, facecolor="white")
        print(f"\nfig saved -> {OUT_FIG}")
    except Exception as e:
        print("fig skipped:", e)

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    print(f"json saved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
