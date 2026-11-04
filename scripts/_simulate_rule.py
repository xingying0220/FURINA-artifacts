#!/usr/bin/env python3
"""模拟新 A4 规则（A2-priority + tie-break）在双低桶的准确率
规则: 1个pass -> 选它; 多个pass -> pass中票最高; 零pass -> 票最高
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
        recs.append({"qid": qid, "gold": gold, "stu": stu_top, "vote": vote_top,
                     "v_margin": v_margin, "p_margin": p_margin,
                     "vote_scores": vote_scores, "verdicts": verdicts,
                     "stu_ok": stu_top == gold, "vote_ok": vote_top == gold})

def sim_rule(rec, single_pass_wins=True):
    """双低桶的模拟规则"""
    verdicts = rec["verdicts"]
    passes = [c for c, vd in verdicts.items() if vd == "pass"]
    vs = rec["vote_scores"]
    if len(passes) == 1 and single_pass_wins:
        return passes[0]
    elif len(passes) >= 2:
        # pass 中票数最高（平票选字母序第一，与 max 行为一致）
        return max(passes, key=lambda c: (vs.get(c, 0), c))
    else:
        return vote_top_of(rec)

def vote_top_of(rec):
    return max(rec["vote_scores"], key=lambda c: (rec["vote_scores"].get(c,0), c))

double_low = [r for r in recs if r["v_margin"] < 0.4 and r["p_margin"] < 0.4]
N = len(recs)
print(f"双低桶: {len(double_low)}")
print(f"  当前学生: {sum(r['stu_ok'] for r in double_low)}")
print(f"  跟票:     {sum(r['vote_ok'] for r in double_low)}")

for spw in [True, False]:
    sim_ok = sum(1 for r in double_low if sim_rule(r, spw) == r["gold"])
    print(f"  模拟规则(single_pass_wins={spw}): {sim_ok}")

# 模拟规则对"仅学生对"(121) 的破坏
stu_only = [r for r in double_low if r["stu_ok"] and not r["vote_ok"]]
stu_only_kept = sum(1 for r in stu_only if sim_rule(r, True) == r["gold"])
print(f"\n仅学生对 {len(stu_only)} 题中, 模拟规则保住: {stu_only_kept}, 丢失: {len(stu_only)-stu_only_kept}")

# 对"仅票对"(163) 的修复
vote_only = [r for r in double_low if not r["stu_ok"] and r["vote_ok"]]
vote_only_fixed = sum(1 for r in vote_only if sim_rule(r, True) == r["gold"])
print(f"仅票对 {len(vote_only)} 题中, 模拟规则救回: {vote_only_fixed}")

# 对"都错"(148) 的修复
both_wrong = [r for r in double_low if not r["stu_ok"] and not r["vote_ok"]]
bw_fixed = sum(1 for r in both_wrong if sim_rule(r, True) == r["gold"])
print(f"都错 {len(both_wrong)} 题中, 模拟规则救回: {bw_fixed}")

# 全局账本（其余桶不变: v>=0.4 跟票, v<0.4&p>=0.4 用学生）
hi_v = sum(1 for r in recs if r["v_margin"] >= 0.4 and r["vote_ok"])
hi_v_p_hi = sum(1 for r in recs if r["v_margin"] < 0.4 and r["p_margin"] >= 0.4 and r["stu_ok"])
dl_sim = sum(1 for r in double_low if sim_rule(r, True) == r["gold"])
total = hi_v + hi_v_p_hi + dl_sim
print(f"\n--- 全局模拟账本 ---")
print(f"  v>=0.4 跟票: {hi_v}")
print(f"  v<0.4&p>=0.4 用模型: {hi_v_p_hi}")
print(f"  双低用模拟规则: {dl_sim}")
print(f"  合计: {total}/{N} = {total/N:.4f}")

# 变体: 双低中"学生原答案若与模拟规则冲突, 信学生"? 不行,不能用gold。变体2: p_margin<0.2才用模拟
for TH in [0.1, 0.2, 0.3]:
    sub = [r for r in recs if r["v_margin"] < 0.4]
    lo = [r for r in sub if r["p_margin"] < TH]
    hi = [r for r in sub if r["p_margin"] >= TH]
    lo_sim = sum(1 for r in lo if sim_rule(r, True) == r["gold"])
    hi_stu = sum(1 for r in hi if r["stu_ok"])
    tot = hi_v + hi_stu + lo_sim
    print(f"  变体 p<{TH} 用模拟规则: {tot}/{N} = {tot/N:.4f} (lo={len(lo)}, lo_sim={lo_sim}, hi_stu={hi_stu})")

# 风险检查: 模拟规则在双低把多少"学生对"改错
dl_broken = sum(1 for r in double_low if r["stu_ok"] and sim_rule(r, True) != r["gold"])
print(f"\n风险: 双低中模拟规则把学生对改错: {dl_broken}")
