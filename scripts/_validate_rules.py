#!/usr/bin/env python3
"""验证提示词新规则的数据支撑:
R1: 全候选 unverifiable 时 A4 跟票
R2: 票数为 0 的候选不可选(除非唯一 pass)
R3: A2 fail 分级(blocking vs non-blocking) - 只能统计 fail 引用内容特征
"""
import json
from collections import Counter
import pyarrow.parquet as pq

STU_FILE = "/root/autodl-tmp/student_t3ret_retrieval_val_results.jsonl"
VAL_FILE = "/root/autodl-tmp/val_payloads.jsonl"
PARTS = ["/root/autodl-tmp/data/2024.parquet", "/root/autodl-tmp/data/2025.parquet", "/root/autodl-tmp/data/2026.parquet"]

id2score = {}
for p in PARTS:
    t = pq.read_table(p, columns=["Id", "Score"])
    for i, s in zip(t.column("Id").to_pylist(), t.column("Score").to_pylist()):
        id2score[i] = s

val = {}
with open(VAL_FILE) as f:
    for line in f:
        r = json.loads(line)
        val[r["QuestionId"]] = r

tea = {}
with open("/root/autodl-tmp/teacher_val_trajectories.jsonl") as f:
    for line in f:
        t = json.loads(line)
        tea[t["QuestionId"]] = t

recs = []
with open(STU_FILE) as f:
    for line in f:
        r = json.loads(line)
        qid = r["QuestionId"]
        v = val.get(qid)
        if not v: continue
        gold = r.get("gold_letter")
        stu_top = r.get("student_top_letter")
        if not gold or not stu_top: continue
        cand_map = v.get("cand_map", {})
        vote_scores = {letter: id2score.get(aid, 0) for letter, aid in cand_map.items()}
        if not vote_scores: continue
        vote_top = max(vote_scores, key=vote_scores.get)
        sv = sorted(vote_scores.values(), reverse=True)
        v_margin = (sv[0] - sv[1]) / max(sum(sv), 1) if len(sv) >= 2 else 1.0
        ranking = r.get("a4_ranking", [])
        if len(ranking) < 2: continue
        ps = sorted([x.get("p_best", 0) for x in ranking], reverse=True)
        p_margin = ps[0] - ps[1] if len(ps) >= 2 else ps[0]
        t = tea.get(qid)
        a2 = t.get("trajectory", {}).get("examinations", {}) if t else {}
        verdicts = {c: (a2.get(c, {}).get("code_verifiable") if isinstance(a2.get(c), dict) else None)
                    for c in vote_scores}
        stu_vote = vote_scores.get(stu_top, 0)
        recs.append({"qid": qid, "gold": gold, "stu": stu_top, "vote": vote_top,
                     "v_margin": v_margin, "p_margin": p_margin, "stu_vote": stu_vote,
                     "vote_scores": vote_scores, "verdicts": verdicts,
                     "stu_ok": stu_top == gold, "vote_ok": vote_top == gold,
                     "gold_verdict": verdicts.get(gold)})

N = len(recs)
stu_wrong = [r for r in recs if not r["stu_ok"]]

# R2: 学生选票0候选
stu_pick_0 = [r for r in recs if r["stu_vote"] == 0]
print(f"R2 学生选票0候选: {len(stu_pick_0)}/{N}")
print(f"  其中正确: {sum(r['stu_ok'] for r in stu_pick_0)} ({sum(r['stu_ok'] for r in stu_pick_0)/max(len(stu_pick_0),1):.3f})")
gold_vote_0 = [r for r in recs if r["vote_scores"].get(r["gold"], 0) == 0]
print(f"  gold票数为0的题: {len(gold_vote_0)} (这些题不能一刀切禁选)")
gold0_stu_ok = sum(r["stu_ok"] for r in gold_vote_0)
print(f"    gold票0但学生选对(选了gold): {gold0_stu_ok}")

# 规则R2模拟: 学生选票0且gold票>0 -> 改选票数top
r2_fix = [r for r in recs if r["stu_vote"] == 0 and r["vote_scores"].get(r["gold"], 0) > 0 and not r["stu_ok"]]
r2_harm = [r for r in recs if r["stu_vote"] == 0 and r["vote_scores"].get(r["gold"], 0) > 0 and r["stu_ok"]]
print(f"  规则R2可救: {len(r2_fix)}, 会误伤: {len(r2_harm)}")

# R1: 全unverifiable时
all_unver = [r for r in recs if all(v == "unverifiable" for v in r["verdicts"].values())]
print(f"\nR1 全候选unverifiable: {len(all_unver)}")
if all_unver:
    print(f"  学生acc: {sum(r['stu_ok'] for r in all_unver)/len(all_unver):.3f}")
    print(f"  票数acc: {sum(r['vote_ok'] for r in all_unver)/len(all_unver):.3f}")
no_pass = [r for r in recs if all(v != "pass" for v in r["verdicts"].values())]
print(f"R1b 无任何pass: {len(no_pass)}")
if no_pass:
    print(f"  学生acc: {sum(r['stu_ok'] for r in no_pass)/len(no_pass):.3f}")
    print(f"  票数acc: {sum(r['vote_ok'] for r in no_pass)/len(no_pass):.3f}")

# R3: 教师A2 fail 的 issues 内容分类(全量)
print("\nR3 教师A2标gold=fail的issues样本:")
fail_gold = [r for r in recs if r["gold_verdict"] == "fail"]
print(f"  gold被标fail总数: {len(fail_gold)}, 其中学生选对: {sum(r['stu_ok'] for r in fail_gold)}")
kw_cnt = Counter()
for r in fail_gold:
    t = tea.get(r["qid"])
    if not t: continue
    issues = t.get("trajectory", {}).get("examinations", {}).get(r["gold"], {}).get("issues", [])
    for it in issues if isinstance(issues, list) else []:
        s = json.dumps(it, ensure_ascii=False).lower() if not isinstance(it, str) else it.lower()
        for kw in ["crash", "error", "wrong", "fail", "not exist", "undefined", "invalid",
                   "syntax", "deprecated", "incomplete", "edge", "robust", "assum"]:
            if kw in s:
                kw_cnt[kw] += 1
for k, c in kw_cnt.most_common(12):
    print(f"  {k}: {c}")
