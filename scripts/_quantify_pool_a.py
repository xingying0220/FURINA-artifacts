#!/usr/bin/env python3
"""量化 Pool A：双低难题中教师A2标gold=pass的案例，按可修复性细分"""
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

pool_a = []  # 双低、学生错、教师A2标gold pass
other_dw = []  # 双低、学生错、其他情况
with open(STU_FILE) as f:
    for line in f:
        r = json.loads(line)
        qid = r["QuestionId"]
        v = val.get(qid)
        if not v: continue
        gold = r.get("gold_letter")
        stu_top = r.get("student_top_letter")
        if not gold or not stu_top: continue
        if r.get("correct"): continue  # 只要学生错的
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
        if not (v_margin < 0.4 and p_margin < 0.4): continue  # 只要双低
        t = tea.get(qid)
        a2 = {}
        if t:
            a2 = t.get("trajectory", {}).get("examinations", {})
        gold_verdict = None
        if isinstance(a2.get(gold), dict):
            gold_verdict = a2[gold].get("code_verifiable")
        # 统计各候选 verdict
        verdicts = {c: (a2.get(c, {}).get("code_verifiable") if isinstance(a2.get(c), dict) else None)
                    for c in vote_scores}
        n_pass = sum(1 for x in verdicts.values() if x == "pass")
        rec = {"qid": qid, "gold": gold, "stu": stu_top, "vote": vote_top,
               "gold_verdict": gold_verdict, "n_pass": n_pass,
               "gold_only_pass": gold_verdict == "pass" and n_pass == 1,
               "vote_ok": vote_top == gold,
               "verdicts": verdicts}
        if gold_verdict == "pass":
            pool_a.append(rec)
        else:
            other_dw.append(rec)

print(f"双低+学生错: {len(pool_a)+len(other_dw)}")
print(f"  Pool A (教师A2标gold=pass): {len(pool_a)}")
print(f"  其他 (gold=unverifiable/fail/缺失): {len(other_dw)}")

# Pool A 细分
print("\n--- Pool A 细分 ---")
vote_right = sum(1 for c in pool_a if c["vote_ok"])
print(f"  票数已对 (跟票即可救): {vote_right}")
print(f"  票数也错: {len(pool_a)-vote_right}")

gold_only = sum(1 for c in pool_a if c["gold_only_pass"])
print(f"  gold是唯一A2-pass (单一pass规则可救, 含票数错): {gold_only}")
gold_only_vote_wrong = sum(1 for c in pool_a if c["gold_only_pass"] and not c["vote_ok"])
print(f"    其中票数也错 (需A4超越票数): {gold_only_vote_wrong}")

# n_pass 分布
print("\n--- Pool A 中 pass 候选数分布 ---")
for k, cnt in sorted(Counter(c["n_pass"] for c in pool_a).items()):
    print(f"  {k} 个pass: {cnt}")

# 可救上限估算
rescue_by_votes = vote_right
rescue_single_pass = gold_only_vote_wrong
print(f"\n--- 估算 ---")
print(f"  跟票可救: +{rescue_by_votes}")
print(f"  单一pass规则额外可救: +{rescue_single_pass}")
print(f"  Pool A 合计可救上限: +{rescue_by_votes + rescue_single_pass}")

# 全局账本
route = 1300
print(f"\n  路由上限: {route}/1857 = {route/1857:.4f}")
print(f"  + Pool A: {route + rescue_by_votes + rescue_single_pass}/1857 = {(route + rescue_by_votes + rescue_single_pass)/1857:.4f}")

# 其他 193 双错 (gold非pass) 中 gold verdict 分布
print("\n--- 双低+学生错+gold非pass 的 verdict 分布 ---")
for k, cnt in Counter(c["gold_verdict"] for c in other_dw).most_common():
    print(f"  {k}: {cnt}")
vote_right_other = sum(1 for c in other_dw if c["vote_ok"])
print(f"  其中票数已对: {vote_right_other}")

# 典型案例：gold唯一pass且票数错
print("\n--- 典型: gold唯一A2-pass 且 票数也错 (前10) ---")
for c in [x for x in pool_a if x["gold_only_pass"] and not x["vote_ok"]][:10]:
    print(f"  Q{c['qid']} gold={c['gold']} stu={c['stu']} vote={c['vote']} verdicts={c['verdicts']}")

with open("/root/autodl-tmp/scripts/pool_a_cases.json", "w") as f:
    json.dump(pool_a, f, ensure_ascii=False, indent=2)
