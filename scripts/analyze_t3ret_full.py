#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""评测结果分析：整体 acc + 票数基线对比 + McNemar + 票数分段 + 长度分桶
只读分析，不加载模型权重（仅 tokenizer 用于长度分桶）。

兼容：
  - 普通结果文件
  - permuted 结果文件（记录带 perm_map: old->new）：票数基线字母经同一映射后再比较
"""
import json, math, argparse

PAYLOADS = "/root/autodl-tmp/val_payloads.jsonl"
PARQUETS = ["/root/autodl-tmp/data/2024.parquet",
            "/root/autodl-tmp/data/2025.parquet",
            "/root/autodl-tmp/data/2026.parquet"]
MODEL_PATH = "/root/autodl-tmp/models/Qwen3.8-27B"


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--label", default="")
    ap.add_argument("--payloads", default=PAYLOADS)
    args = ap.parse_args()

    # 1. 结果（按 QuestionId 去重，保留最后一条）
    recs = {}
    with open(args.results, encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
                recs[int(r["QuestionId"])] = r
            except Exception:
                continue
    recs = list(recs.values())
    n = len(recs)
    n_ok = sum(1 for r in recs if r.get("status") == "ok")
    n_err = n - n_ok
    n_correct = sum(1 for r in recs if r.get("correct"))
    n_disputed = sum(1 for r in recs if r.get("disputed"))
    acc = n_correct / n if n else 0
    lo, hi = wilson(n_correct, n)
    n_perm = sum(1 for r in recs if r.get("permuted"))
    print(f"===== {args.label or args.results} =====")
    print(f"permuted记录={n_perm}/{n}")
    print("=== 整体 ===")
    print(f"n={n}  ok={n_ok}  error={n_err}")
    print(f"acc(全量)={acc:.4f}  Wilson95%=[{lo:.4f},{hi:.4f}]")
    if n_ok:
        print(f"acc(仅ok)={n_correct/n_ok:.4f}")
    print(f"disputed={n_disputed} ({n_disputed/n:.4f})")
    disp = [r for r in recs if r.get("disputed")]
    ndisp = [r for r in recs if not r.get("disputed")]
    if disp:
        print(f"  disputed子集 acc={sum(1 for r in disp if r.get('correct'))/len(disp):.4f} (n={len(disp)})")
    if ndisp:
        print(f"  非disputed acc={sum(1 for r in ndisp if r.get('correct'))/len(ndisp):.4f} (n={len(ndisp)})")

    # 2. payloads
    qid2p = {}
    with open(args.payloads, encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
                qid2p[int(r["QuestionId"])] = r
            except Exception:
                continue

    # 3. score map
    import pandas as pd
    score_map = {}
    for pq in PARQUETS:
        df = pd.read_parquet(pq, columns=["Id", "Score"])
        for _, row in df.iterrows():
            score_map[int(row["Id"])] = int(row["Score"])
    print(f"\nscore_map={len(score_map)} payloads={len(qid2p)}")

    # 4. 票数基线 + 分段
    def vote_info(qid):
        p = qid2p.get(qid)
        if not p:
            return None
        cand_map = p.get("cand_map", {})
        scores = {c: score_map.get(int(aid), 0) for c, aid in cand_map.items()}
        if not scores:
            return None
        mx = max(scores.values())
        tops = [c for c, s in scores.items() if s == mx]
        if mx <= 0:
            seg = "zero"
        elif len(tops) > 1:
            seg = "tie"
        else:
            seg = "unique"
        return {"top": tops[0], "seg": seg}

    stats = {"zero": [0, 0, 0], "tie": [0, 0, 0], "unique": [0, 0, 0]}  # [n, student, vote]
    vote_n = vote_c = 0
    b = c_ = 0
    both_right = both_wrong = 0
    for r in recs:
        qid = int(r["QuestionId"])
        vi = vote_info(qid)
        if vi is None:
            continue
        pm = r.get("perm_map")  # permuted 时 old->new
        vote_top = vi["top"]
        if pm:
            vote_top = pm.get(vote_top, vote_top)
        gold = r.get("gold_letter")
        stu_ok = bool(r.get("correct"))
        vot_ok = (vote_top == gold)
        s = stats[vi["seg"]]
        s[0] += 1
        s[1] += stu_ok
        s[2] += vot_ok
        vote_n += 1
        vote_c += vot_ok
        if stu_ok and not vot_ok:
            b += 1
        elif not stu_ok and vot_ok:
            c_ += 1
        elif stu_ok and vot_ok:
            both_right += 1
        else:
            both_wrong += 1

    print("\n=== 票数基线对比 ===")
    print(f"票数基线 acc={vote_c/vote_n:.4f} (n={vote_n})")
    print(f"学生     acc={n_correct/n:.4f} (n={n})  delta={n_correct/n - vote_c/vote_n:+.4f}")
    chi2 = (abs(b - c_) - 1) ** 2 / (b + c_) if (b + c_) else float("nan")
    try:
        from scipy.stats import chi2 as chi2dist
        pval = 1 - chi2dist.cdf(chi2, 1) if b + c_ else float("nan")
    except Exception:
        pval = float("nan")
    print(f"McNemar: b(学生对/票错)={b} c(学生错/票对)={c_} 都对={both_right} 都错={both_wrong}")
    print(f"  chi2(校正)={chi2:.4f} p={pval:.4g}" if b + c_ else "  无分歧对，无法检验")

    print("\n=== 票数分段（学生 vs 票数基线）===")
    names = {"zero": "零票(全候选<=0票)", "tie": "同票(最高票并列)", "unique": "唯一最高票"}
    for k in ["zero", "tie", "unique"]:
        nn, sc, vc = stats[k]
        if nn:
            print(f"{names[k]}: n={nn}  学生={sc/nn:.4f}  票数={vc/nn:.4f}  delta={(sc-vc)/nn:+.4f}")
        else:
            print(f"{names[k]}: n=0")

    # 5. 检索案例数分布
    nrc = [r.get("n_retrieved_cases", 0) for r in recs]
    if any(nrc):
        import statistics
        hit = sum(1 for x in nrc if x > 0)
        acc_hit = [r for r in recs if r.get("n_retrieved_cases", 0) > 0]
        acc_nohit = [r for r in recs if not r.get("n_retrieved_cases", 0)]
        print(f"\n=== 检索注入 ===")
        print(f"命中(>=1 case): {hit}/{n} ({hit/n:.4f})  mean={statistics.mean(nrc):.2f}")
        if acc_hit:
            print(f"  命中子集 acc={sum(1 for r in acc_hit if r.get('correct'))/len(acc_hit):.4f} (n={len(acc_hit)})")
        if acc_nohit:
            print(f"  未命中子集 acc={sum(1 for r in acc_nohit if r.get('correct'))/len(acc_nohit):.4f} (n={len(acc_nohit)})")

    # 6. 长度分桶（payload user 文本 token 数）
    print("\n=== 长度分桶（payload user token 数）===")
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
        buck = {"le": [0, 0], "gt": [0, 0]}
        for r in recs:
            p = qid2p.get(int(r["QuestionId"]))
            if not p:
                continue
            ntok = len(tok.encode(p.get("user", "")))
            k = "le" if ntok <= 2048 else "gt"
            buck[k][0] += 1
            buck[k][1] += bool(r.get("correct"))
        for k, label in [("le", "<=2048"), ("gt", ">2048")]:
            nn, cc = buck[k]
            if nn:
                print(f"{label}: n={nn}  acc={cc/nn:.4f}")
            else:
                print(f"{label}: n=0")
    except Exception as e:
        print(f"长度分桶失败: {e}")

    print("\nANALYSIS_DONE")


if __name__ == "__main__":
    main()
