#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把三处待产出的结果直接生成可粘贴的 LaTeX 表。

覆盖：
  1. 交叉编码器对照（val/test，含与 full chain 的配对 McNemar）
  2. canonical(woA2+a3route) 在 SO test 的结果（含与 full chain / votes 的比较）
  3. SemEval-2017 Task 3 Subtask A 零样本结果，与官方 ACC@01 排名的已发表系统并列

设计原则：缺文件就跳过该表并打印缺失路径，不报错退出，方便在数据还没到齐时
反复运行。所有数字都从逐题记录现算，不读手工汇总，避免口径漂移。
用法（服务器）：
  python scripts/make_pending_tables.py
  python scripts/make_pending_tables.py --base /root/autodl-tmp --out-dir paper_data
本地试跑：
  python scripts/make_pending_tables.py --base . --out-dir paper_data
"""
import argparse
import json
import math
import os


# 官方 SemEval-2017 Task 3 Subtask A 成绩（primary runs）。
# ACC@01 取自各队 *_primary.txt.score 的 SYS 列，MAP 取自 _results/results_subtask_A.tab。
# 注意：.tab 最后一列的 "Acc" 是候选级标签分类准确率（78.43 等），不是 Acc@1，
# 不能与我们的 top-1 指标并列；这里一律用 ACC@01。
PUBLISHED = [
    # (team, ACC@01, MAP)
    ("KeLP", 89.08, 88.43),
    ("Beihang-MSRA", 88.40, 88.24),
    ("IIT-UHH", 87.03, 86.88),
    ("ECNU", 87.03, 86.72),
    ("bunji", 86.69, 86.58),
]
SEMEVAL_IR_ACC1 = 73.38      # 官方 IR baseline 的 ACC@01
SEMEVAL_IR_MAP = 72.61       # 同一 .score 文件里 IR 列的 MAP
SEMEVAL_ALLGOOD_ACC1 = 51.19  # 官方 "all Good" baseline 的 ACC@01


def load_jsonl(path):
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def mcnemar_exact(n10, n01):
    """精确 McNemar（双侧）。n10: A 对 B 错；n01: A 错 B 对。"""
    n = n10 + n01
    if n == 0:
        return 1.0
    k = min(n10, n01)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / (2 ** n)
    return min(1.0, 2 * tail)


def fmt_p(p):
    if p >= 0.9995:
        return "1.0000"
    if p >= 0.001:
        return f"{p:.4f}"
    exp = int(math.floor(math.log10(p)))
    mant = p / (10 ** exp)
    return f"${mant:.1f}" + "\\mathrm{e}{-}" + f"{abs(exp)}$"


def fmt_pp(x):
    return f"${x:+.1f}\\pp$"


def norm_pred(rec):
    """统一取出 (qid, pred, gold, votes_pred, status)。"""
    return (
        str(rec.get("QuestionId")),
        (rec.get("student_top_letter") or rec.get("xenc_top_letter") or "").strip(),
        (rec.get("gold_letter") or "").strip(),
        (rec.get("vote_top_letter") or "").strip(),
        rec.get("status"),
    )


def index(records):
    out = {}
    for r in records:
        qid, pred, gold, vpred, status = norm_pred(r)
        out[qid] = {"pred": pred, "gold": gold, "vote": vpred, "status": status}
    return out


def is_correct(rec):
    return bool(rec["gold"]) and rec["pred"] == rec["gold"]


def accuracy(recs):
    n = len(recs)
    hit = sum(1 for r in recs if is_correct(r))
    return hit / n if n else 0.0, hit, n


def paired(idx_a, idx_b, only_both=True):
    """返回 (n10, n01)：A 对 B 错 / A 错 B 对。"""
    common = sorted(set(idx_a) & set(idx_b))
    n10 = n01 = 0
    for q in common:
        a = is_correct(idx_a[q])
        b = is_correct(idx_b[q])
        if a and not b:
            n10 += 1
        elif b and not a:
            n01 += 1
    return n10, n01, len(common)


def parse_failures(records):
    bad = 0
    for r in records:
        qid, pred, gold, vpred, status = norm_pred(r)
        if not pred or (status and status != "ok"):
            bad += 1
    return bad


def table_xenc(base, out_dir, rep, full_val="", full_test=""):
    rp = os.path.join(base, "paper_data", "xenc_baseline_report.json")
    if not os.path.exists(rp):
        print(f"[skip] xenc report missing: {rp}")
        return None
    r = load_json(rp)
    rows, stats = [], {"report": r}

    full_test_p = full_test or os.path.join(base, "student_combo_test_results.jsonl")
    splits = {"val": full_val, "test": full_test_p}

    for split, full_path in splits.items():
        pr = os.path.join(base, f"xenc_predictions_{split}.jsonl")
        if not os.path.exists(pr):
            print(f"[skip] xenc predictions missing: {pr}")
            continue
        x = index(load_jsonl(pr))
        acc_x = r["splits"].get(split, {}).get("acc")
        n_x = r["splits"].get(split, {}).get("n")
        if acc_x is None:
            acc_x = accuracy(list(x.values()))[0]
        if full_path and os.path.exists(full_path):
            f = index(load_jsonl(full_path))
            n10, n01, common = paired(x, f)
            acc_f, _, n_f = accuracy(list(f.values()))
            p = mcnemar_exact(n10, n01)
            stats[split] = {"xenc_acc": round(acc_x, 4), "full_acc": round(acc_f, 4),
                            "n_full": n_f, "n10": n10, "n01": n01, "p": p}
            rows.append(
                f"{split.capitalize()} & {acc_x:.4f} & {acc_f:.4f} & "
                f"{n10}/{n01} & {fmt_p(p)} \\\\"
            )
        else:
            stats[split] = {"xenc_acc": round(acc_x, 4), "full_acc": None}
            rows.append(f"{split.capitalize()} & {acc_x:.4f} & --- & --- & --- \\\\")
        stats[split]["n_xenc"] = n_x

    if not rows:
        return None
    tex = "\n".join([
        "\\begin{table}[t]",
        "\\centering",
        "\\footnotesize",
        "\\begin{tabular}{llrrr}",
        "\\toprule",
        "Split & Cross-encoder & Full chain & $n_{10}/n_{01}$ & $p$ \\\\",
        "\\midrule",
        *rows,
        "\\bottomrule",
        "\\end{tabular}",
        "\\caption{A cross-encoder ranker trained on exactly the training split,",
        "scored on the same items with the same label as the selection pipeline.",
        "The cross-encoder sees all candidates in one forward pass and has no",
        "modules; "
        "$n_{10}/n_{01}$ counts questions where the cross-encoder is right and the",
        "pipeline wrong (or the reverse), and $p$ is the exact McNemar test on",
        "those discordant pairs.}",
        "\\label{tab:xenc}",
        "\\end{table}",
        "",
    ])
    path = os.path.join(out_dir, "tab_xenc.tex")
    with open(path, "w", encoding="utf-8") as f:
        f.write(tex)
    print(f"[ok] {path}")
    rep["xenc"] = stats
    return stats


def table_canonical_test(base, out_dir, rep, full_test=""):
    cp = os.path.join(base, "student_canonical_test_results.jsonl")
    fp = full_test or os.path.join(base, "student_combo_test_results.jsonl")
    if not os.path.exists(cp):
        print(f"[skip] canonical test results missing: {cp}")
        return None
    can = load_jsonl(cp)
    idx_c = index(can)
    acc_c, hit_c, n_c = accuracy(list(idx_c.values()))
    votes_c = sum(1 for r in idx_c.values() if r["vote"] and r["vote"] == r["gold"]) / max(1, len(idx_c))
    stats = {"canonical": {"acc": round(acc_c, 4), "n": n_c, "hit": hit_c,
                           "votes_acc": round(votes_c, 4),
                           "parse_failures": parse_failures(can)}}
    count_cell, p_cell = "---", "---"

    if os.path.exists(fp):
        idx_f = index(load_jsonl(fp))
        acc_f, _, n_f = accuracy(list(idx_f.values()))
        n10, n01, common = paired(idx_c, idx_f)
        p = mcnemar_exact(n10, n01)
        stats["full"] = {"acc": round(acc_f, 4), "n": n_f,
                         "n10": n10, "n01": n01, "p": p, "joint": common}
        count_cell, p_cell = f"{n10}/{n01}", fmt_p(p)
        full_acc_cell = f"{acc_f:.4f}"
    else:
        full_acc_cell = "---"

    rows = [
        f"\\texttt{{woA2+a3route}} & \\textbf{{{acc_c:.4f}}} & "
        f"{fmt_pp((acc_c - votes_c) * 100)} & {count_cell} & {p_cell} \\\\",
        f"full chain & {full_acc_cell} & --- & --- & --- \\\\",
        f"votes & {votes_c:.4f} & --- & --- & --- \\\\",
    ]

    tex = "\n".join([
        "\\begin{table}[t]",
        "\\centering",
        "\\footnotesize",
        "\\begin{tabular}{llrrr}",
        "\\toprule",
        "System & Acc & $\\Delta$ vs votes & $n_{10}/n_{01}$ (canonical vs full) & $p$ \\\\",
        "\\midrule",
        *rows,
        "\\bottomrule",
        "\\end{tabular}",
        "\\caption{Stack Overflow test ($n{=}1{,}860$) for the canonical",
        "\\texttt{woA2+a3route} configuration. This configuration was selected on",
        "the validation grid, so the row is a post-selection check rather than an",
        "unbiased held-out estimate; the pre-declared full chain is the held-out",
        "number. $n_{10}/n_{01}$ counts questions where the canonical variant is",
        "right and the full chain wrong (or the reverse), and $p$ is the exact",
        "McNemar test on those discordant pairs.}",
        "\\label{tab:canonical_test}",
        "\\end{table}",
        "",
    ])
    path = os.path.join(out_dir, "tab_canonical_test.tex")
    with open(path, "w", encoding="utf-8") as f:
        f.write(tex)
    print(f"[ok] {path}")
    rep["canonical_test"] = stats
    return stats


def table_semeval(base, out_dir, rep):
    rp = os.path.join(base, "paper_data", "semeval_zeroshot_report.json")
    if not os.path.exists(rp):
        print(f"[skip] semeval report missing: {rp}")
        return None
    s = load_json(rp)
    ours = s["acc_at_1"] * 100
    rows = []
    for team, acc1, mAP in PUBLISHED:
        rows.append(f"{team} (primary, in-domain) & {acc1:.2f} & {mAP:.2f} \\\\")
    rows.append(f"\\midrule")
    rows.append(f"IR baseline (official) & {SEMEVAL_IR_ACC1:.2f} & {SEMEVAL_IR_MAP:.2f} \\\\")
    rows.append(f"All-Good baseline (official) & {SEMEVAL_ALLGOOD_ACC1:.2f} & --- \\\\")
    rows.append(f"\\midrule")
    rows.append(f"\\sysname{{}} (zero-shot) & {ours:.2f} & --- \\\\")

    tex = "\n".join([
        "\\begin{table}[t]",
        "\\centering",
        "\\footnotesize",
        "\\begin{tabular}{lrr}",
        "\\toprule",
        "System & Acc@1 & MAP \\\\",
        "\\midrule",
        *rows,
        "\\bottomrule",
        "\\end{tabular}",
        "\\caption{SemEval-2017 Task 3 Subtask A (English, Qatar Living;",
        f"{s['n_threads']} threads, {s['n_scorable_with_good']} with at least one",
        f"\\emph{{Good}} comment, so the attainable ceiling is",
        f"{s['ceiling_acc']*100:.2f}). Officially published systems are ranked by",
        "MAP and were trained on the task's own training data; our row is",
        "zero-shot with no in-domain training and with all votes set to zero,",
        "so the comparison bounds transfer rather than claims parity. Acc@1 is",
        "the official ACC@01 column (top-ranked comment is \\emph{Good});",
        "the classification-accuracy column of the official table is a",
        "per-comment label accuracy and is therefore not comparable and not",
        "reported here.}",
        "\\label{tab:semeval}",
        "\\end{table}",
        "",
    ])
    path = os.path.join(out_dir, "tab_semeval.tex")
    with open(path, "w", encoding="utf-8") as f:
        f.write(tex)
    print(f"[ok] {path}")
    rep["semeval"] = {"ours_acc1": round(ours, 2),
                      "report": s,
                      "published_acc1": {t: a for t, a, _ in PUBLISHED},
                      "ir_acc1": SEMEVAL_IR_ACC1}
    return rep["semeval"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="/root/autodl-tmp")
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--full-val", default="",
                    help="full-chain val results (用于 xenc 的 val 配对；不传则 val 只报 acc)")
    ap.add_argument("--full-test", default="",
                    help="full-chain test results（默认 <base>/student_combo_test_results.jsonl）")
    args = ap.parse_args()
    out_dir = args.out_dir or os.path.join(args.base, "paper_data")
    os.makedirs(out_dir, exist_ok=True)

    rep = {}
    table_xenc(args.base, out_dir, rep, args.full_val, args.full_test)
    table_canonical_test(args.base, out_dir, rep, args.full_test)
    table_semeval(args.base, out_dir, rep)

    rp = os.path.join(out_dir, "pending_tables.json")
    with open(rp, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=1, ensure_ascii=False)
    print(f"[ok] {rp}")
    if not rep:
        print("[warn] 三份产物都不存在，未生成任何表（链路尚未跑完）")


if __name__ == "__main__":
    main()
