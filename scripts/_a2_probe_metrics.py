# -*- coding: utf-8 -*-
"""A2 提示词探测的 A2 级指标: 幻觉率 + gold/非gold fail 区分度 + 下游 acc 对比
用法: _a2_probe_metrics.py <a2_cache> <results_jsonl> [--acc]
  <results_jsonl> 提供 gold_letter 与学生答案
"""
import json, re, sys

BASE = "/root/autodl-tmp"
A2C = sys.argv[1] if len(sys.argv) > 1 else f"{BASE}/stage_cache/combo_A2.jsonl"
STU = sys.argv[2] if len(sys.argv) > 2 else f"{BASE}/ablation/student_full_single.jsonl"
PAY = f"{BASE}/val_payloads.jsonl"


def norm(s):
    return re.sub(r"\s+", " ", (s or "")).strip().lower()


def snippet_in_text(snip, text):
    sn, tx = norm(snip), norm(text)
    if len(sn) < 4:
        return None
    if sn in tx:
        return True
    sn2 = re.sub(r"[`'\"()\[\]{}]", "", sn)
    tx2 = re.sub(r"[`'\"()\[\]{}]", "", tx)
    return sn2 in tx2


pay = {}
for line in open(PAY, encoding="utf-8"):
    r = json.loads(line)
    pay[int(r["QuestionId"])] = r.get("user", "")

# gold letters 来自结果文件
golds = {}
stu = {}
for line in open(STU, encoding="utf-8"):
    r = json.loads(line)
    if r.get("status") == "ok" and r.get("student_top_letter"):
        qid = int(r["QuestionId"])
        golds[qid] = r["gold_letter"]
        stu[qid] = r

# A2 级指标
g_tot = g_fail = ng_tot = ng_fail = 0
fail_tot = hallu = nosnip = 0
parse_fail = 0
for line in open(A2C, encoding="utf-8"):
    r = json.loads(line)
    parsed = r.get("parsed")
    if not isinstance(parsed, dict):
        parse_fail += 1
        continue
    qid = int(r["QuestionId"])
    gold = golds.get(qid)
    exam = parsed.get("examinations") or {}
    for letter, e in exam.items():
        if not isinstance(e, dict):
            continue
        v = e.get("code_verifiable")
        is_gold = (letter == gold)
        if is_gold:
            g_tot += 1
        else:
            ng_tot += 1
        if v == "fail":
            if is_gold:
                g_fail += 1
            else:
                ng_fail += 1
            fail_tot += 1
            issues = e.get("issues") or []
            snips = [it.get("snippet", "") if isinstance(it, dict) else str(it)
                     for it in issues]
            snips = [x for x in snips if x]
            if not snips:
                nosnip += 1
                continue
            checks = [snippet_in_text(x, pay.get(qid, "")) for x in snips]
            checks = [c for c in checks if c is not None]
            if checks and not any(checks):
                hallu += 1

print(f"[A2 cache] parse_fail={parse_fail}")
print(f"[A2-level] fail判决={fail_tot}  无引用={nosnip}  引用幻觉={hallu}  "
      f"幻觉率={hallu/max(fail_tot,1):.4f}")
print(f"[A2-level] fail率 gold={g_fail}/{g_tot}={g_fail/max(g_tot,1):.4f}  "
      f"非gold={ng_fail}/{ng_tot}={ng_fail/max(ng_tot,1):.4f}  "
      f"区分度={(ng_fail/max(ng_tot,1))/max(g_fail/max(g_tot,1),1e-9):.2f}x")

# 下游 acc 对比 (--acc 时与 full_single 对照)
if "--acc" in sys.argv:
    fs = f"{BASE}/ablation/student_full_single.jsonl"
    base = {}
    for line in open(fs, encoding="utf-8"):
        r = json.loads(line)
        if r.get("status") == "ok" and r.get("student_top_letter"):
            base[int(r["QuestionId"])] = r
    common = sorted(set(stu) & set(base))
    acc_a = sum(stu[q]["student_top_letter"] == stu[q]["gold_letter"] for q in common) / len(common)
    acc_b = sum(base[q]["student_top_letter"] == base[q]["gold_letter"] for q in common) / len(common)
    print(f"[downstream] n={len(common)}  probe_acc={acc_a:.4f}  full_single={acc_b:.4f}  "
          f"delta={acc_a-acc_b:+.4f}")
