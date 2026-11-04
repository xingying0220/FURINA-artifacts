#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Hybrid gate 实测：学习"何时信 A4、何时信票数"

数据源（全部决策时可见，不含 gold 泄漏）：
- a4_votes_full_results.jsonl      有票 A4: ranking/p_best/disputed + 标签 correct/vote_correct
- teacher_trajectories_t3_retrieval.jsonl  A2 examinations / A3 critiques / 无票内容 A4 ranking
- parquet Score                    票数 margin/total

两个 LightGBM: P(A4 correct | X), P(vote correct | X)
推理: route = argmax; confidence = max prob -> risk-coverage
Split: 60/20/20 by qid, seed=42
"""
import json
import numpy as np
import pandas as pd
import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score

A4_FILE = "/root/autodl-tmp/a4_votes_full_results.jsonl"
TRAJ_FILE = "/root/autodl-tmp/teacher_trajectories_t3_retrieval.jsonl"
PARQUETS = ["/root/autodl-tmp/data/2024.parquet",
            "/root/autodl-tmp/data/2025.parquet",
            "/root/autodl-tmp/data/2026.parquet"]
OUT = "/root/autodl-tmp/gate_outputs"

import os
os.makedirs(OUT, exist_ok=True)


def build_score_map():
    m = {}
    for pq in PARQUETS:
        df = pd.read_parquet(pq, columns=["Id", "Score"])
        for aid, s in zip(df["Id"].to_numpy(), df["Score"].to_numpy()):
            m[int(aid)] = int(s)
    return m


def letter_top(d, cands):
    """dict letter->numeric, 返回最大（并列字母序）"""
    best, bv = None, -1e18
    for c in cands:
        v = d.get(c)
        if v is not None and v > bv:
            bv, best = v, c
    return best


def main():
    print("loading...", flush=True)
    score_map = build_score_map()
    print(f"score_map={len(score_map)}", flush=True)

    # A4 full
    a4 = {}
    with open(A4_FILE, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            a4[int(r["qid"])] = r
    print(f"a4 rows={len(a4)}", flush=True)

    # traj
    rows = []
    skipped = 0
    with open(TRAJ_FILE, encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except Exception:
                continue
            qid = int(r.get("QuestionId", -1))
            if r.get("status") != "ok" or qid not in a4:
                skipped += 1
                continue
            t = r.get("trajectory", {})
            if not all(k in t for k in ["examinations", "critiques", "ranking"]):
                skipped += 1
                continue
            cand_map = r.get("candidate_map", {})
            cands = sorted(cand_map.keys())
            if len(cands) < 2:
                skipped += 1
                continue

            # ---- 票数特征 ----
            vscores = {c: score_map.get(int(cand_map[c]), 0) for c in cands}
            vmax = max(vscores.values())
            order = sorted(cands, key=lambda c: (-vscores[c], c))
            vote_top = order[0]
            vote_margin = vscores[order[0]] - vscores[order[1]]
            vote_total = sum(vscores.values())
            is_zero = int(vmax == 0)
            is_tied = int(vmax > 0 and vote_margin == 0)

            # ---- 有票 A4 ----
            a4r = a4[qid]
            rank = a4r.get("ranking", [])
            pmap = {x.get("candidate"): float(x.get("p_best", 0)) for x in rank}
            pvals = sorted(pmap.values(), reverse=True)
            a4_p_top = pvals[0] if pvals else 0.0
            a4_p_gap = (pvals[0] - pvals[1]) if len(pvals) > 1 else 1.0
            a4_top = rank[0]["candidate"] if rank else None

            # ---- 无票内容 A4 ----
            crank = t.get("ranking", [])
            cpmap = {x.get("candidate"): float(x.get("p_best", 0)) for x in crank}
            cpvals = sorted(cpmap.values(), reverse=True)
            ct_p_top = cpvals[0] if cpvals else 0.0
            ct_p_gap = (cpvals[0] - cpvals[1]) if len(cpvals) > 1 else 1.0
            ct_top = letter_top(cpmap, cands)

            # ---- A2 ----
            exams = t.get("examinations", {})
            a2_pass, a2_issues = {}, {}
            for c in cands:
                e = exams.get(c, {})
                a2_pass[c] = int(str(e.get("code_verifiable", "")).lower() == "pass")
                iss = e.get("issues", [])
                a2_issues[c] = len(iss) if isinstance(iss, list) else 0
            # A2 指向：pass 中 issues 最少，否则 issues 最少
            a2_top = sorted(cands, key=lambda c: (-a2_pass[c], a2_issues[c], c))[0]

            # ---- A3: 聚合每个 answerer critique.scores ----
            crits = t.get("critiques", {})
            acc = {c: [] for c in cands}
            for _, cv in crits.items():
                sc = cv.get("scores", {}) if isinstance(cv, dict) else {}
                for c in cands:
                    v = sc.get(c)
                    if isinstance(v, (int, float)):
                        acc[c].append(float(v))
            a3_mean = {c: (float(np.mean(acc[c])) if acc[c] else np.nan) for c in cands}
            a3_top = letter_top({c: (v if not np.isnan(v) else None) for c, v in a3_mean.items()}, cands)

            # ---- 一致性 ----
            votes_agree = [int(ct_top == vote_top), int(a2_top == vote_top), int(a3_top == vote_top)]
            ptrs = [ct_top, a2_top, a3_top]
            all_consensus = int(len(set(ptrs)) == 1)

            rows.append({
                "qid": qid,
                "gold": a4r.get("gold"),
                # 票数
                "n_cands": len(cands), "vmax": vmax, "vote_margin": vote_margin,
                "vote_total": vote_total, "is_zero": is_zero, "is_tied": is_tied,
                # 有票 A4
                "a4_p_top": a4_p_top, "a4_p_gap": a4_p_gap, "a4_override": int(a4_top != vote_top),
                # 内容 A4
                "ct_p_top": ct_p_top, "ct_p_gap": ct_p_gap,
                "ct_agree_vote": int(ct_top == vote_top),
                # A2
                "a2_n_pass": sum(a2_pass.values()),
                "a2_total_issues": sum(a2_issues.values()),
                "a2_issues_votetop": a2_issues.get(vote_top, 0),
                "a2_votetop_pass": a2_pass.get(vote_top, 0),
                "a2_agree_vote": int(a2_top == vote_top),
                # A3
                "a3_score_votetop": a3_mean.get(vote_top),
                "a3_agree_vote": int(a3_top == vote_top),
                # 一致性
                "n_reports_agree": sum(votes_agree), "all_consensus": all_consensus,
                # 标签
                "y_a4": int(bool(a4r.get("correct"))),
                "y_vote": int(bool(a4r.get("vote_correct"))),
            })

    df = pd.DataFrame(rows)
    print(f"joined rows={len(df)} skipped={skipped}", flush=True)

    FEATURES = ["n_cands", "vmax", "vote_margin", "vote_total", "is_zero", "is_tied",
                "a4_p_top", "a4_p_gap", "a4_override",
                "ct_p_top", "ct_p_gap", "ct_agree_vote",
                "a2_n_pass", "a2_total_issues", "a2_issues_votetop", "a2_votetop_pass",
                "a2_agree_vote", "a3_score_votetop", "a3_agree_vote",
                "n_reports_agree", "all_consensus"]

    # split 60/20/20
    qids = np.array(sorted(df["qid"].unique()))
    rng = np.random.RandomState(42)
    rng.shuffle(qids)
    n = len(qids)
    tr_ids = set(qids[: int(n * 0.6)])
    va_ids = set(qids[int(n * 0.6): int(n * 0.8)])
    te_ids = set(qids[int(n * 0.8):])
    df["split"] = df["qid"].apply(lambda q: "train" if q in tr_ids else ("val" if q in va_ids else "test"))
    print(df["split"].value_counts().to_dict(), flush=True)

    Xtr, ytr_a4, ytr_v = df[df.split == "train"][FEATURES], df[df.split == "train"].y_a4, df[df.split == "train"].y_vote
    Xva, yva_a4, yva_v = df[df.split == "val"][FEATURES], df[df.split == "val"].y_a4, df[df.split == "val"].y_vote
    Xte = df[df.split == "test"][FEATURES]

    def fit_lgb(y, yva, tag):
        m = lgb.LGBMClassifier(n_estimators=500, learning_rate=0.03, num_leaves=31,
                               min_child_samples=50, subsample=0.85, colsample_bytree=0.85,
                               reg_lambda=1.0, random_state=42, n_jobs=-1, verbose=-1)
        m.fit(Xtr, y, eval_set=[(Xva, yva)],
              callbacks=[lgb.early_stopping(40, verbose=False)])
        print(f"{tag}: best_iter={m.best_iteration_}", flush=True)
        return m

    print("training gates...", flush=True)
    m_a4 = fit_lgb(ytr_a4, yva_a4, "gate_A4")
    m_v = fit_lgb(ytr_v, yva_v, "gate_vote")

    te = df[df.split == "test"].copy()
    te["p_a4"] = m_a4.predict_proba(Xte)[:, 1]
    te["p_vote"] = m_v.predict_proba(Xte)[:, 1]
    te["route_a4"] = (te["p_a4"] > te["p_vote"]).astype(int)

    # 路由后正确性
    te["hybrid_correct"] = np.where(te["route_a4"] == 1, te["y_a4"], te["y_vote"])
    te["conf"] = np.maximum(te["p_a4"], te["p_vote"])
    te["oracle_correct"] = np.maximum(te["y_a4"], te["y_vote"])

    def acc(s):
        return s.mean()

    print("\n" + "=" * 60)
    print(f"TEST N={len(te)}")
    print("=" * 60)
    print(f"A4 acc     : {acc(te.y_a4):.4f}")
    print(f"Vote acc   : {acc(te.y_vote):.4f}")
    print(f"Hybrid acc : {acc(te.hybrid_correct):.4f}  (route A4: {te.route_a4.mean()*100:.1f}% of q)")
    print(f"Oracle acc : {acc(te.oracle_correct):.4f}")
    print(f"AUC gate_A4   : {roc_auc_score(te.y_a4, te.p_a4):.4f}")
    print(f"AUC gate_vote : {roc_auc_score(te.y_vote, te.p_vote):.4f}")

    # 分场景
    te["scene"] = np.where(te.is_zero == 1, "zero",
                    np.where(te.is_tied == 1, "tied", "unique"))
    print("\nby scene (vote / A4 / hybrid / oracle):")
    for s in ["zero", "tied", "unique"]:
        g = te[te.scene == s]
        print(f"  {s:6s} n={len(g):4d}  {acc(g.y_vote):.4f} / {acc(g.y_a4):.4f} / "
              f"{acc(g.hybrid_correct):.4f} / {acc(g.oracle_correct):.4f}")

    # ---- risk-coverage ----
    def selective_curve(correct, conf):
        order = np.argsort(-conf.to_numpy())
        c = correct.to_numpy()[order]
        N = len(c)
        covs = np.arange(1, N + 1) / N
        run_acc = np.cumsum(c) / np.arange(1, N + 1)
        return covs, run_acc

    cov_h, acc_h = selective_curve(te.hybrid_correct, te.conf)
    cov_a, acc_a = selective_curve(te.y_a4, te.p_a4)
    cov_v, acc_v = selective_curve(te.y_vote, te.p_vote)

    print("\nselective acc at coverage:")
    print("  coverage   A4      vote    hybrid")
    for target in [1.0, 0.9, 0.7, 0.5]:
        def at(cov, ac):
            i = np.searchsorted(cov, target)
            return ac[min(i, len(ac) - 1)]
        print(f"    {target:.2f}    {at(cov_a,acc_a):.4f}  {at(cov_v,acc_v):.4f}  {at(cov_h,acc_h):.4f}")

    # 图 1: risk-coverage
    plt.figure(figsize=(7, 5))
    plt.plot(cov_a, 1 - acc_a, label="A4 selective", lw=2)
    plt.plot(cov_v, 1 - acc_v, label="Vote selective", lw=2)
    plt.plot(cov_h, 1 - acc_h, label="Hybrid selective", lw=2.5, color="crimson")
    plt.xlabel("Coverage"); plt.ylabel("Risk (1 - accuracy)")
    plt.title("Risk-Coverage on test set")
    plt.legend(); plt.grid(alpha=0.3); plt.xlim(0, 1); plt.ylim(0, 0.6)
    plt.tight_layout()
    plt.savefig(f"{OUT}/risk_coverage.png", dpi=140)
    plt.close()

    # 图 2: 特征重要性（gate_A4）
    imp = sorted(zip(FEATURES, m_a4.feature_importances_), key=lambda x: -x[1])
    plt.figure(figsize=(8, 6))
    labels = [x[0] for x in imp][::-1]
    vals = [x[1] for x in imp][::-1]
    plt.barh(labels, vals, color="steelblue")
    plt.title("Gate feature importance (predict A4 correct)")
    plt.tight_layout()
    plt.savefig(f"{OUT}/gate_feature_importance.png", dpi=140)
    plt.close()

    te.to_csv(f"{OUT}/gate_test_predictions.csv", index=False)
    print(f"\nsaved -> {OUT}/ (risk_coverage.png, gate_feature_importance.png, gate_test_predictions.csv)")


if __name__ == "__main__":
    main()
