#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""白送三件套（纯 CPU 重分析，不占 GPU）：
1. route_t 敏感性扫描：对每个消融格，用记录内字段闭式重算 pick(t)，
   pick(t) = vote_top if (vote_top is not None and vote_margin >= t and a4_top != vote_top) else a4_top
   并断言 t=0.3 时与原评测逐条一致（sanity check）。
2. 候选数分层：SO 格 join val_payloads.jsonl 取 |cand_map|，按 2/3/4/5+ 分层 acc；CV 全 2 候选仅确认。
3. 成本-效果表：阶段耗时取自冷跑(full)的 stage cache mtime 差（2026-10-25），
   每配置成本 = 所需阶段耗时之和；输出 est GPU-h / calls/q / acc / acc-per-hour。
"""
import json, os, argparse
from collections import defaultdict

ABL = "/root/autodl-tmp/ablation"
VAL_PAYLOADS = "/root/autodl-tmp/val_payloads.jsonl"
OUT_JSON = os.path.join(ABL, "robustness_report.json")

TS = [0.0, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6]

# 阶段耗时（小时），来源：冷跑 full 的 stage_cache_cv mtime 差 + 链日志
# full start 15:51:50 -> A1 cache 18:13:14 -> A2 20:20:04 -> A3 22:33:33 -> full done 01:21:03
STAGE_H = {"A1": 2.357, "A2": 2.114, "A3": 2.224, "A4": 2.789}   # 合计 9.484h, n=1800
N_CV = 1800

# (显示名, 文件名, 域, 是否计入主表)
CV_CELLS = [
    ("cv_full",         "student_cv_full.jsonl",         "CV", True),
    ("cv_a3route",      "student_cv_a3route.jsonl",      "CV", True),
    ("cv_woA2_a3route", "student_cv_woA2_a3route.jsonl", "CV", True),
    ("cv_woA2",         "student_cv_woA2.jsonl",         "CV", True),
    ("cv_woA3",         "student_cv_woA3.jsonl",         "CV", True),
    ("cv_woA1",         "student_cv_woA1.jsonl",         "CV", True),
    ("cv_woA4_true",    "student_cv_woA4_true.jsonl",    "CV", True),
]
SO_CELLS = [
    ("so_a4only",       "student_a4only.jsonl",          "SO", True),
    ("so_full",         "student_full_single.jsonl",     "SO", True),
    ("so_a3route",      "student_a3route.jsonl",         "SO", True),
    ("so_woA2_a3route", "student_woA2_a3route.jsonl",    "SO", True),
    ("so_woA2",         "student_woA2.jsonl",            "SO", True),
    ("so_woA3",         "student_woA3.jsonl",            "SO", True),
    ("so_woA1",         "student_woA1.jsonl",            "SO", True),
    ("so_woRET",        "student_woRET.jsonl",           "SO", True),
]
# 各配置推理期所需阶段（决定成本与 calls/q）
STAGE_SETS = {
    "full": ["A1", "A2", "A3", "A4"], "a3route": ["A1", "A2", "A3", "A4"],
    "woA2_a3route": ["A1", "A3", "A4"], "woA2": ["A1", "A3", "A4"],
    "woA3": ["A1", "A2", "A4"], "woA1": ["A2", "A3", "A4"],
    "woA4_true": ["A1", "A2", "A3"], "a4only": ["A4"], "woRET": ["A1", "A2", "A3", "A4"],
}


def load(fp):
    recs = []
    with open(fp, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                recs.append(json.loads(line))
    return recs


def a4_top(r):
    rk = r.get("a4_ranking") or []
    return rk[0].get("candidate") if rk else None


def pick_at(r, t):
    top = a4_top(r)
    vtop = r.get("vote_top_letter")
    margin = r.get("vote_margin") or 0.0
    if vtop is not None and margin >= t and top != vtop:
        return vtop
    return top


def cell_stats(recs, ts):
    accs = {}
    for t in ts:
        accs[t] = sum(1 for r in recs if pick_at(r, t) == r["gold_letter"]) / len(recs)
    return accs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_json", default=OUT_JSON)
    args = ap.parse_args()
    report = {"route_t_sweep": {}, "cand_strat": {}, "cost_table": {}, "notes": []}

    # ---------- 1. route_t 敏感性 ----------
    print("=" * 100)
    print("1) route_t 敏感性扫描（闭式重算；t=0 等价于纯票数基线，t=0.3 应与原评测逐条一致）")
    print("=" * 100)
    for name, fn, dom, main_ in CV_CELLS + SO_CELLS:
        fp = os.path.join(ABL, fn)
        if not os.path.exists(fp):
            print(f"[skip] {name}: {fn} 不存在")
            continue
        recs = load(fp)
        # sanity: t=0.3 重算 vs 原始 student_top_letter 逐条一致
        mism = sum(1 for r in recs if pick_at(r, 0.3) != r.get("student_top_letter"))
        n = len(recs)
        accs = cell_stats(recs, TS)
        base_acc = sum(1 for r in recs if r["correct"]) / n
        # 边界记录：margin 恰在阈值附近（4dp 舍入可能影响比较）
        near_b = sum(1 for r in recs if abs((r.get("vote_margin") or 0) - 0.3) < 5e-4)
        print(f"\n[{name}] n={n} 原acc={base_acc:.4f} t=0.3重算={accs[0.3]:.4f} "
              f"mismatch={mism} margin≈0.3边界记录={near_b}")
        print("   t:      " + "  ".join(f"{t:>6}" for t in TS))
        print("   acc:    " + "  ".join(f"{accs[t]:.4f}" for t in TS))
        print(f"   极差(t=0.15~0.45): {max(accs[t] for t in TS if 0.15 <= t <= 0.45):.4f} "
              f"/ {min(accs[t] for t in TS if 0.15 <= t <= 0.45):.4f} "
              f"摆幅={max(accs[t] for t in TS if 0.15 <= t <= 0.45) - min(accs[t] for t in TS if 0.15 <= t <= 0.45):+.4f}")
        report["route_t_sweep"][name] = {
            "n": n, "orig_acc": round(base_acc, 4),
            "recompute_acc_t03": round(accs[0.3], 4), "mismatch_t03": mism,
            "acc_by_t": {str(t): round(accs[t], 4) for t in TS},
        }

    # ---------- 2. 候选数分层 ----------
    print("\n" + "=" * 100)
    print("2) 候选数分层 acc（SO join val_payloads 取 |cand_map|；CV 全部 2 候选）")
    print("=" * 100)
    cand_len = {}
    if os.path.exists(VAL_PAYLOADS):
        with open(VAL_PAYLOADS, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                cand_len[r["QuestionId"]] = len(r.get("cand_map", {}))
    for name, fn, dom, main_ in SO_CELLS:
        fp = os.path.join(ABL, fn)
        if not (os.path.exists(fp) and cand_len):
            continue
        recs = load(fp)
        buckets = defaultdict(lambda: [0, 0])   # bucket -> [correct, total]
        for r in recs:
            k = cand_len.get(r["QuestionId"])
            if k is None:
                continue
            b = "2" if k == 2 else ("3" if k == 3 else ("4" if k == 4 else "5+"))
            buckets[b][0] += int(bool(r["correct"]))
            buckets[b][1] += 1
        if not buckets:
            continue
        parts = []
        for b in ("2", "3", "4", "5+"):
            c, t = buckets.get(b, [0, 0])
            if t:
                parts.append(f"|cand|={b}: {c}/{t}={c/t:.4f}")
        print(f"[{name}] " + "  ".join(parts))
        report["cand_strat"][name] = {
            b: {"acc": round(v[0] / v[1], 4), "n": v[1]}
            for b, v in buckets.items() if v[1]}

    # ---------- 3. 成本-效果表 ----------
    print("\n" + "=" * 100)
    print("3) 成本-效果表（CV 域, n=1800；阶段耗时取自冷跑 stage cache mtime，2026-10-25）")
    print("=" * 100)
    hdr = (f"{'config':<16}{'stages':<22}{'GPU-h':>7}{'calls/q':>9}"
           f"{'acc':>8}{'acc/GPU-h':>11}{'dAcc vs full':>14}")
    print(hdr)
    print("-" * len(hdr))
    base_full = None
    rows = {}
    cv_acc = {name: report["route_t_sweep"][name]["orig_acc"]
              for name, _, _, _ in CV_CELLS if name in report["route_t_sweep"]}
    for name, fn, dom, main_ in CV_CELLS:
        key = name.replace("cv_", "")
        stages = STAGE_SETS.get(key)
        if stages is None:
            continue
        h = sum(STAGE_H[s] for s in stages)
        calls = len(stages)
        acc = cv_acc.get(name)
        row = {"stages": stages, "gpu_h": round(h, 2), "calls_per_q": calls, "acc": acc}
        if name == "cv_full":
            base_full = (h, acc)
        rows[name] = row
    for name, row in rows.items():
        h, acc, calls = row["gpu_h"], row["acc"], row["calls_per_q"]
        aph = acc / h if h > 0 else None
        dacc = (acc - base_full[1]) if (acc is not None and base_full[1] is not None) else None
        aph_s = f"{aph:.4f}" if aph is not None else "  n/a"
        dacc_s = f"{dacc:+.4f}" if dacc is not None else "   n/a"
        print(f"{name:<16}{','.join(row['stages']):<22}{h:>7.2f}{calls:>9}"
              f"{acc:>8.4f}{aph_s:>11}{dacc_s:>14}")
        row["acc_per_gpu_h"] = round(aph, 4) if aph is not None else None
        row["dacc_vs_full"] = round(dacc, 4) if dacc is not None else None
    report["cost_table"] = rows
    print("\n注：a4only 未在 CV 上跑过（SO 上 0.7260）；若补跑 CV a4only（约 2.8h GPU）"
          "将填充成本-效果曲线最低成本端的关键点。")
    print("注：a3route 与 full 调用数相同（A3 始终生成，仅少注入 token）；"
          "woA4_true 的 acc 低是因 41.6% 题无答案可给。")

    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    print(f"\n[saved] {args.out_json}")


if __name__ == "__main__":
    main()
