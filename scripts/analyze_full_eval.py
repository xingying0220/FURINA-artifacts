#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""分析全量评测结果：校准、disputed子集、票数失效子集、票数基线对比"""
import json, math, sys

RESULTS = "/root/autodl-tmp/student_t1_a3fix_val_results.jsonl"
PAYLOADS = "/root/autodl-tmp/teacher_payloads.jsonl"

# 加载 payloads（含票数信息）
qid2votes = {}
with open(PAYLOADS, encoding="utf-8") as f:
    for line in f:
        try:
            r = json.loads(line)
            qid = int(r["QuestionId"])
            # 票数信息在 user 文本里，但更可靠的是从 payloads 的其他字段
            # 先看有没有直接字段
            votes = r.get("total_votes")
            if votes is None:
                # 尝试从 candidates 提取
                cands = r.get("candidates", [])
                votes = sum(c.get("score", 0) for c in cands if isinstance(c, dict))
            qid2votes[qid] = votes
        except:
            continue

# 加载结果
recs = []
with open(RESULTS, encoding="utf-8") as f:
    for line in f:
        try:
            r = json.loads(line)
            recs.append(r)
        except:
            continue

n = len(recs)
n_ok = sum(1 for r in recs if r.get("status") == "ok")
n_err = n - n_ok
n_correct = sum(1 for r in recs if r.get("correct"))
n_disputed = sum(1 for r in recs if r.get("disputed"))

print(f"=== 基本信息 ===")
print(f"n={n} ok={n_ok} error={n_err} correct={n_correct}")
print(f"top1_acc={n_correct/n:.4f}")
print(f"valid_acc={n_correct/n_ok:.4f}" if n_ok else "N/A")
print(f"error_rate={n_err/n:.4f}")
print(f"disputed_rate={n_disputed/n:.4f}")

# --- disputed 子集分析 ---
print(f"\n=== Disputed 子集分析 ===")
disp_recs = [r for r in recs if r.get("disputed")]
nondisp_recs = [r for r in recs if not r.get("disputed")]
disp_correct = sum(1 for r in disp_recs if r.get("correct"))
nondisp_correct = sum(1 for r in nondisp_recs if r.get("correct"))
print(f"disputed: n={len(disp_recs)} acc={disp_correct/len(disp_recs):.4f}" if disp_recs else "disputed: n=0")
print(f"non-disputed: n={len(nondisp_recs)} acc={nondisp_correct/len(nondisp_recs):.4f}" if nondisp_recs else "non-disputed: n=0")
if disp_recs and nondisp_recs:
    disp_err = 1 - disp_correct/len(disp_recs)
    nondisp_err = 1 - nondisp_correct/len(nondisp_recs)
    print(f"disputed error_rate={disp_err:.4f}  non-disputed error_rate={nondisp_err:.4f}")
    print(f"disputed 是否更容易错: {'是' if disp_err > nondisp_err else '否'}")

# --- 票数子集分析 ---
print(f"\n=== 票数子集分析 ===")
# 零票题（票数<=0）
zero_vote_qids = {q for q, v in qid2votes.items() if v <= 0}
nonzero_qids = {q for q, v in qid2votes.items() if v > 0}

zero_recs = [r for r in recs if int(r["QuestionId"]) in zero_vote_qids]
nonzero_recs = [r for r in recs if int(r["QuestionId"]) in nonzero_qids]
zero_correct = sum(1 for r in zero_recs if r.get("correct"))
nonzero_correct = sum(1 for r in nonzero_recs if r.get("correct"))

print(f"零票题: n={len(zero_recs)} acc={zero_correct/len(zero_recs):.4f}" if zero_recs else "零票题: n=0")
print(f"非零票题: n={len(nonzero_recs)} acc={nonzero_correct/len(nonzero_recs):.4f}" if nonzero_recs else "非零票题: n=0")

# 票数基线（选最高票答案）
# 从 payloads 加载 gold + candidates
qid2gold = {}
qid2topvote = {}
with open(PAYLOADS, encoding="utf-8") as f:
    for line in f:
        try:
            r = json.loads(line)
            qid = int(r["QuestionId"])
            qid2gold[qid] = r.get("gold_letter")
            cands = r.get("candidates", [])
            if cands:
                # 找票数最高的
                best = max(cands, key=lambda c: c.get("score", 0) if isinstance(c, dict) else 0)
                qid2topvote[qid] = best.get("letter") if isinstance(best, dict) else None
        except:
            continue

# 票数基线 acc（在评测集上）
vote_correct = 0
vote_total = 0
for r in recs:
    qid = int(r["QuestionId"])
    if qid in qid2gold and qid in qid2topvote:
        vote_total += 1
        if qid2topvote[qid] == qid2gold[qid]:
            vote_correct += 1

print(f"\n=== 票数基线对比（同评测集）===")
print(f"票数基线: n={vote_total} acc={vote_correct/vote_total:.4f}" if vote_total else "N/A")
print(f"学生:     n={n_ok} acc={n_correct/n_ok:.4f}" if n_ok else "N/A")

# 票数基线在非零票题上的 acc
vote_nz_correct = 0
vote_nz_total = 0
for r in recs:
    qid = int(r["QuestionId"])
    if qid in qid2gold and qid in qid2topvote and qid in nonzero_qids:
        vote_nz_total += 1
        if qid2topvote[qid] == qid2gold[qid]:
            vote_nz_correct += 1

print(f"\n非零票题上:")
print(f"  票数基线: n={vote_nz_total} acc={vote_nz_correct/vote_nz_total:.4f}" if vote_nz_total else "  N/A")
nz_student_correct = sum(1 for r in nonzero_recs if r.get("correct"))
print(f"  学生:     n={len(nonzero_recs)} acc={nz_student_correct/len(nonzero_recs):.4f}" if nonzero_recs else "  N/A")

# 零票题上
vote_z_correct = 0
vote_z_total = 0
for r in recs:
    qid = int(r["QuestionId"])
    if qid in qid2gold and qid in qid2topvote and qid in zero_vote_qids:
        vote_z_total += 1
        if qid2topvote[qid] == qid2gold[qid]:
            vote_z_correct += 1

print(f"\n零票题上:")
print(f"  票数基线: n={vote_z_total} acc={vote_z_correct/vote_z_total:.4f}" if vote_z_total else "  N/A")
z_student_correct = sum(1 for r in zero_recs if r.get("correct"))
print(f"  学生:     n={len(zero_recs)} acc={z_student_correct/len(zero_recs):.4f}" if zero_recs else "  N/A")

# --- 校准分析 (ECE, Brier) ---
print(f"\n=== 校准分析 ===")
# A4 的 ranking 里取 top1 的 p_best 作为置信度
# 计算 ECE (10 bins)
bins = [[] for _ in range(10)]
sq_error_sum = 0
n_calib = 0

for r in recs:
    if r.get("status") != "ok":
        continue
    ranking = r.get("a4_ranking", [])
    if not ranking:
        continue
    p = ranking[0].get("p_best", 0.0)
    p = max(0.0, min(1.0, float(p)))
    correct = 1 if r.get("correct") else 0
    bin_idx = min(int(p * 10), 9)
    bins[bin_idx].append((p, correct))
    sq_error_sum += (p - correct) ** 2
    n_calib += 1

# ECE
ece = 0
for i, items in enumerate(bins):
    if not items:
        continue
    avg_conf = sum(p for p, _ in items) / len(items)
    avg_acc = sum(c for _, c in items) / len(items)
    ece += len(items) / n_calib * abs(avg_conf - avg_acc)

# Brier
brier = sq_error_sum / n_calib if n_calib else 0

print(f"n_calib={n_calib}")
print(f"ECE={ece:.4f}")
print(f"Brier={brier:.4f}")

# 分组详细
print(f"\n  bin |  n  | avg_conf | avg_acc  |  |diff|")
print(f"  ----|-----|----------|----------|-------")
for i, items in enumerate(bins):
    if not items:
        continue
    avg_conf = sum(p for p, _ in items) / len(items)
    avg_acc = sum(c for _, c in items) / len(items)
    lo, hi = i/10, (i+1)/10
    print(f"  [{lo:.1f}-{hi:.1f}) | {len(items):3d} | {avg_conf:.4f}   | {avg_acc:.4f}   | {abs(avg_conf-avg_acc):.4f}")

# --- Risk-Coverage (弃权曲线) ---
print(f"\n=== Risk-Coverage (按置信度弃权) ===")
# 按 p_best 排序，从低到高弃权
conf_recs = []
for r in recs:
    if r.get("status") != "ok":
        continue
    ranking = r.get("a4_ranking", [])
    if not ranking:
        continue
    p = ranking[0].get("p_best", 0.0)
    p = max(0.0, min(1.0, float(p)))
    conf_recs.append((p, 1 if r.get("correct") else 0))

conf_recs.sort(key=lambda x: x[0], reverse=True)
n_cr = len(conf_recs)
print(f"  coverage | threshold | acc | n")
for cov_target in [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0]:
    k = max(1, int(n_cr * cov_target))
    subset = conf_recs[:k]
    acc = sum(c for _, c in subset) / len(subset)
    thresh = subset[-1][0]
    print(f"  {cov_target:.2f}     | {thresh:.4f}    | {acc:.4f} | {len(subset)}")
