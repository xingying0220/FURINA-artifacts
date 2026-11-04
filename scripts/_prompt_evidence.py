#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""为 A1-A4 提示词逐条规则挖掘论文例证。
数据源:
  - teacher_trajectories_t3ret_correct.jsonl (教师正确轨迹, 训练数据来源)
  - high_conf_wrong_cases.jsonl (margin>0.6 高置信错例)
  - student_t3ret_v2_results.jsonl (学生 v2 评测)
  - student_t1_val_results.jsonl (学生无检索评测)
  - val_payloads.jsonl (票数/gold/candidates)
输出: /root/autodl-tmp/prompt_evidence.json
"""
import json, re

BASE = "/root/autodl-tmp/"

def load_jsonl(path):
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out

def short(s, n=220):
    s = str(s).replace("\n", " ")
    return s[:n] + ("..." if len(s) > n else "")

teach = load_jsonl(BASE + "teacher_trajectories_t3ret_correct.jsonl")
wrong = load_jsonl(BASE + "high_conf_wrong_cases.jsonl")
v2 = load_jsonl(BASE + "student_t3ret_v2_results.jsonl")
t1 = load_jsonl(BASE + "student_t1_val_results.jsonl")
payloads = {p["QuestionId"]: p for p in load_jsonl(BASE + "val_payloads.jsonl")}

# 票数: parquet Id->Score, 经 cand_map 映射
import pandas as pd
score_map = {}
for pq in ["2024.parquet", "2025.parquet", "2026.parquet"]:
    df = pd.read_parquet(BASE + "data/" + pq, columns=["Id", "Score"])
    for qid_, sc_ in zip(df["Id"].values, df["Score"].values):
        score_map[int(qid_)] = int(sc_)

def votes_of(qid):
    cm = (payloads.get(qid) or {}).get("cand_map") or {}
    return {c: score_map.get(int(aid), 0) for c, aid in cm.items()}

def title_of(qid):
    u = (payloads.get(qid) or {}).get("user") or ""
    m = re.match(r"Title: (.*)\n", u)
    return short(m.group(1), 100) if m else short(u, 100)

ev = {}

# ---------- A1: success_criteria 区分 blocking/ideal ----------
a1_ex = []
for t in teach:
    p = t.get("trajectory", {}).get("profile", {})
    sc = p.get("success_criteria", "")
    # blocking/ideal 双层表述的例子
    if re.search(r"(unblock|blocker|runs|error gone|immediate)", sc, re.I) and len(a1_ex) < 3 and p.get("confidence") == "high":
        pid = t["QuestionId"]
        pl = payloads.get(pid, {})
        a1_ex.append({
            "qid": pid, "intent": p.get("intent_type"),
            "success_criteria": short(sc, 200),
            "gold": t.get("gold_letter"), "teacher_top": t.get("teacher_top_letter"),
        })
ev["a1_success_criteria"] = a1_ex

# ---------- A2: fail 须引用原文 (STRONG CLAIM 正面例: fail+quote) ----------
a2_fail_quote = []
for t in teach:
    ex = t.get("trajectory", {}).get("examinations", {})
    for cand, e in ex.items():
        if not isinstance(e, dict):
            continue
        if e.get("code_verifiable") == "fail" and e.get("issues") and len(a2_fail_quote) < 3:
            a2_fail_quote.append({
                "qid": t["QuestionId"], "cand": cand,
                "issues": [short(i, 160) for i in e["issues"]],
            })
ev["a2_fail_with_quote"] = a2_fail_quote

# ---------- A2: 检索泄漏 (t3ret 错 t1 对的翻转题) ----------
v2map = {r["QuestionId"]: r for r in v2 if r.get("status") == "ok"}
t1map = {r["QuestionId"]: r for r in t1 if r.get("status") == "ok"}
flip_bad = []  # 检索后由对变错
flip_good = []  # 检索后由错变对
for qid, r1 in t1map.items():
    r3 = v2map.get(qid)
    if not r3:
        continue
    if r1["correct"] and not r3["correct"]:
        flip_bad.append({
            "qid": qid,
            "gold": r3["gold_letter"],
            "t1_top": r1["student_top_letter"], "t3ret_top": r3["student_top_letter"],
            "t3ret_a4_reason": short(r3.get("a4_ranking", [{}])[0].get("reason", ""), 120),
            "title": title_of(qid),
        })
    elif (not r1["correct"]) and r3["correct"]:
        flip_good.append(qid)
flip_bad.sort(key=lambda x: x["qid"])
ev["a2_retrieval_flip_bad"] = flip_bad[:6]
ev["a2_retrieval_flip_bad_n"] = len(flip_bad)
ev["a2_retrieval_flip_good_n"] = len(flip_good)

# ---------- A3: 完美主义反向考量 (gold A3 分低但仍被选) ----------
a3_ex = []
for t in teach:
    tr = t.get("trajectory", {})
    cr = tr.get("critiques", {})
    gold = t.get("gold_letter")
    if gold in cr:
        sc = cr[gold].get("scores", {})
        try:
            tot = sum(int(v) for v in sc.values())
        except (ValueError, TypeError):
            continue
        tc = cr[gold].get("top_concern", "")
        if tot <= 12 and t.get("gold_agreement") and len(a3_ex) < 3:
            a3_ex.append({
                "qid": t["QuestionId"], "gold": gold, "gold_scores_sum": tot,
                "top_concern": short(tc, 160),
                "teacher_p_best": tr.get("ranking", [{}])[0].get("p_best") if tr.get("ranking") else None,
            })
ev["a3_low_score_still_gold"] = a3_ex

# ---------- A4: margin>=0.3 应跟票 (高置信错例=违反 VOTE STRATEGY 的代价) ----------
a4_margin = []
for w in wrong:
    if w.get("margin", 0) >= 0.5 and w.get("vote_top1") == w.get("gold") and len(a4_margin) < 3:
        st = w.get("student_a4", {})
        rk = st.get("ranking", [{}])
        a4_margin.append({
            "qid": w["QuestionId"], "margin": w["margin"],
            "votes": w.get("vote_scores"), "gold": w["gold"],
            "student_top1": w["student_top1"],
            "student_p_best": rk[0].get("p_best") if rk else None,
            "student_reason": short(rk[0].get("reason", ""), 120) if rk else "",
            "title": short(w.get("title", ""), 100),
        })
ev["a4_vote_strategy_violated"] = a4_margin

# ---------- A4: ZERO-VOTE RULE (学生选票0, gold有票) ----------
a4_zero = []
for r in v2:
    if not r.get("correct") and r.get("status") == "ok":
        vs = votes_of(r["QuestionId"])
        top = r["student_top_letter"]
        if vs.get(top) == 0 and any(v > 0 for k, v in vs.items() if k != top):
            a4_zero.append({
                "qid": r["QuestionId"], "student_top": top, "gold": r["gold_letter"],
                "votes": vs, "title": title_of(r["QuestionId"]),
            })
# 行为统计: 学生 v2 在所有题上把票0候选排第一的频率与其中 gold 有票的比例
zero_top1 = [r for r in v2 if r.get("status") == "ok"
             and votes_of(r["QuestionId"]).get(r["student_top_letter"]) == 0]
zero_top1_gold_has_votes = [r for r in zero_top1
                            if any(v > 0 for k, v in votes_of(r["QuestionId"]).items() if k != r["student_top_letter"])]
ev["a4_zero_vote_student_wrong_n"] = len(a4_zero)
ev["a4_zero_vote_examples"] = a4_zero[:3]
ev["a4_zero_top1_n"] = len(zero_top1)
ev["a4_zero_top1_wrong_when_gold_voted"] = sum(1 for r in zero_top1_gold_has_votes if not r["correct"])

# ---------- A4: ARITY EFFECT (按候选数统计 v2 acc) ----------
arity = {}
for r in v2:
    if r.get("status") != "ok":
        continue
    pl = payloads.get(r["QuestionId"], {})
    ncand = len(pl.get("cand_map") or pl.get("candidates") or {})
    key = ncand if ncand <= 3 else (4 if ncand == 4 else "5+")
    a = arity.setdefault(key, [0, 0])
    a[0] += 1
    a[1] += 1 if r["correct"] else 0
ev["arity_acc_v2"] = {str(k): {"n": v[0], "acc": round(v[1] / v[0], 4)} for k, v in sorted(arity.items(), key=lambda x: str(x[0]))}

# ---------- 退守 tau=0.40: guard 改对/改错例 ----------
guard_good, guard_bad = [], []
for r in v2:
    if r.get("status") != "ok":
        continue
    rk = r.get("a4_ranking") or []
    if len(rk) < 2:
        continue
    p1, p2 = rk[0].get("p_best", 0), rk[1].get("p_best", 0)
    if p1 - p2 >= 0.40:
        continue
    vs = votes_of(r["QuestionId"])
    if not vs:
        continue
    vote_top = max(vs, key=vs.get)
    if vote_top == r["student_top_letter"]:
        continue
    rec = {
        "qid": r["QuestionId"], "student_top": r["student_top_letter"],
        "student_p": p1, "vote_top": vote_top, "vote_top_votes": vs.get(vote_top),
        "gold": r["gold_letter"], "votes": vs,
        "title": title_of(r["QuestionId"]),
    }
    if vote_top == r["gold_letter"] and len(guard_good) < 3:
        guard_good.append(rec)
    elif vote_top != r["gold_letter"] and r["student_top_letter"] == r["gold_letter"] and len(guard_bad) < 2:
        guard_bad.append(rec)
ev["guard_tau040_good"] = guard_good
ev["guard_tau040_bad"] = guard_bad

with open(BASE + "prompt_evidence.json", "w", encoding="utf-8") as f:
    json.dump(ev, f, ensure_ascii=False, indent=1)
print("saved", {k: (len(v) if isinstance(v, list) else v) for k, v in ev.items()})
