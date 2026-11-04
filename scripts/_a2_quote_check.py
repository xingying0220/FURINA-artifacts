# -*- coding: utf-8 -*-
"""A2 fail 判决的引用真实性核查 + 全局 fail 统计
1) 全部 1857 题: A2 fail 率(gold vs 非gold), fail 判决的区分度
2) 错题中的 fail 判决: 引用的 snippet 是否真出现在候选人原文中(幻觉检测)
   -> 若幻觉占比高, 程序化"引用校验"可直接降级虚假 fail, 挽回 kill_gold
"""
import json, re

BASE = "/root/autodl-tmp"
STU = f"{BASE}/ablation/student_full_single.jsonl"
A2C = f"{BASE}/stage_cache/combo_A2.jsonl"
PAY = f"{BASE}/val_payloads.jsonl"

stu, a2 = {}, {}
for line in open(STU, encoding="utf-8"):
    r = json.loads(line)
    if r.get("status") == "ok" and r.get("student_top_letter"):
        stu[int(r["QuestionId"])] = r
for line in open(A2C, encoding="utf-8"):
    r = json.loads(line)
    a2[int(r["QuestionId"])] = r.get("parsed") or {}


def norm(s):
    return re.sub(r"\s+", " ", (s or "")).strip().lower()


def snippet_in_text(snip, text):
    sn, tx = norm(snip), norm(text)
    if len(sn) < 4:
        return None  # 太短无法判
    if sn in tx:
        return True
    # 模糊: 去掉引号/括号后再试
    sn2 = re.sub(r"[`'\"()\[\]{}]", "", sn)
    tx2 = re.sub(r"[`'\"()\[\]{}]", "", tx)
    return sn2 in tx2


def seg_of(votes):
    vs = list(votes.values())
    if not vs:
        return "none"
    mx = max(vs)
    if mx == 0:
        return "zero"
    return "tied" if sum(1 for v in vs if v == mx) > 1 else "top"


# ---- 1) 全局 fail 统计 ----
g_fail = g_tot = ng_fail = ng_tot = 0
fail_on_gold_by_seg = {}
for q, s in stu.items():
    exam = (a2.get(q) or {}).get("examinations") or {}
    gold = s["gold_letter"]
    seg = seg_of(s.get("votes", {}))
    for letter, e in exam.items():
        if not isinstance(e, dict):
            continue
        v = e.get("code_verifiable")
        if letter == gold:
            g_tot += 1
            g_fail += (v == "fail")
            if v == "fail":
                fail_on_gold_by_seg[seg] = fail_on_gold_by_seg.get(seg, 0) + 1
        else:
            ng_tot += 1
            ng_fail += (v == "fail")

print(f"A2 fail 率: gold={g_fail}/{g_tot}={g_fail/max(g_tot,1):.4f}  "
      f"非gold={ng_fail}/{ng_tot}={ng_fail/max(ng_tot,1):.4f}  "
      f"区分度={ng_fail/max(ng_tot,1)/max(g_fail/max(g_tot,1),1e-9):.2f}x")
print(f"A2 fail gold 的分段分布: {fail_on_gold_by_seg}")

# ---- 2) 错题中 fail 判决的引用核查 ----
need = {}
for q, s in stu.items():
    if s["student_top_letter"] == s["gold_letter"]:
        continue
    exam = (a2.get(q) or {}).get("examinations") or {}
    gold, chosen = s["gold_letter"], s["student_top_letter"]
    for role, letter in (("gold", gold), ("chosen", chosen)):
        e = exam.get(letter)
        if isinstance(e, dict) and e.get("code_verifiable") == "fail":
            need.setdefault(q, []).append((role, letter, e.get("issues") or []))

if need:
    pay = {}
    for line in open(PAY, encoding="utf-8"):
        r = json.loads(line)
        q = int(r["QuestionId"])
        if q in need:
            pay[q] = r.get("user", "")

stats = {"gold": dict(tot=0, snip=0, hallu=0, nosnip=0),
         "chosen": dict(tot=0, snip=0, hallu=0, nosnip=0)}
ex_hallu = []
for q, items in need.items():
    text = pay.get(q, "")
    for role, letter, issues in items:
        st = stats[role]
        st["tot"] += 1
        snips = []
        for it in issues:
            if isinstance(it, dict):
                snips += [it.get("snippet") or it.get("quote") or it.get("evidence") or ""]
            elif isinstance(it, str):
                snips.append(it)
        snips = [x for x in snips if x]
        if not snips:
            st["nosnip"] += 1
            continue
        st["snip"] += 1
        checks = [snippet_in_text(x, text) for x in snips]
        checks = [c for c in checks if c is not None]
        if checks and not any(checks):
            st["hallu"] += 1
            if len(ex_hallu) < 6:
                ex_hallu.append((q, role, letter, snips[0][:80]))

print()
for role, st in stats.items():
    print(f"{role}: fail判决={st['tot']}  有引用={st['snip']}  无引用={st['nosnip']}  "
          f"引用幻觉(未命中原文)={st['hallu']}"
          f"{'  幻觉率=%.2f' % (st['hallu']/st['snip']) if st['snip'] else ''}")
print()
print("幻觉示例 (qid, role, letter, snippet):")
for e in ex_hallu:
    print("  ", e)

# 预估: 对 kill_gold 中幻觉 fail 降级后的可回收量
kg = sum(1 for q, items in need.items() for role, _, _ in items if role == "gold")
print(f"\n错题中 gold 被 fail 的总数={kg} (即 kill_gold)")
print("若幻觉 fail 全部降级为 unverifiable, 理论上界回收 = kill_gold中幻觉数;")
print("实际回收需乘以 A4 翻转比例(零票/并列段高, 唯一最高票段受路由限制)")
