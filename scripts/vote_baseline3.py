import json, pandas as pd

# parquet
score_map = {}
for year in [2024, 2025, 2026]:
    df = pd.read_parquet(f"/root/autodl-tmp/data/{year}.parquet")
    for _, row in df[df["PostTypeId"] == 2].iterrows():
        score_map[int(row["Id"])] = int(row["Score"])

# 用 val_payloads.jsonl（eval 脚本用的文件）
qid2cand = {}
qid2gold = {}
with open("/root/autodl-tmp/val_payloads.jsonl", encoding="utf-8") as f:
    for line in f:
        try:
            r = json.loads(line)
            qid = int(r["QuestionId"])
            qid2cand[qid] = r.get("cand_map", {})
            qid2gold[qid] = r.get("gold_letter")
        except:
            continue

# eval qids
eval_qids = set()
recs = []
with open("/root/autodl-tmp/student_t1_a3fix_val_results.jsonl", encoding="utf-8") as f:
    for line in f:
        try:
            r = json.loads(line)
            eval_qids.add(int(r["QuestionId"]))
            recs.append(r)
        except:
            continue

# 票数基线
vote_correct = 0
vote_total = 0
zero_vote = 0
nz_qids = set()

for qid in eval_qids:
    cm = qid2cand.get(qid, {})
    gold = qid2gold.get(qid)
    if not cm or not gold:
        continue
    best_letter = max(cm, key=lambda l: score_map.get(int(cm[l]), 0))
    total_votes = sum(score_map.get(int(aid), 0) for aid in cm.values())
    if total_votes <= 0:
        zero_vote += 1
    else:
        nz_qids.add(qid)
    vote_total += 1
    if best_letter == gold:
        vote_correct += 1

print(f"=== 票数基线（同 {vote_total} 评测集）===")
print(f"vote_acc={vote_correct/vote_total:.4f}")
print(f"zero_vote={zero_vote} ({zero_vote/vote_total:.1%})")

# 非零票子集
nz_vote_c = sum(1 for qid in nz_qids if max(qid2cand[qid], key=lambda l: score_map.get(int(qid2cand[qid][l]), 0)) == qid2gold[qid])
print(f"非零票: vote_acc={nz_vote_c/len(nz_qids):.4f} (n={len(nz_qids)})")

# 学生在非零票子集
nz_s_c = sum(1 for r in recs if int(r["QuestionId"]) in nz_qids and r.get("correct"))
nz_s_t = sum(1 for r in recs if int(r["QuestionId"]) in nz_qids and r.get("status") == "ok")
print(f"非零票: student_acc={nz_s_c/nz_s_t:.4f} (n={nz_s_t})")

# 零票子集
z_qids = set()
for qid in eval_qids:
    cm = qid2cand.get(qid, {})
    if not cm:
        continue
    total = sum(score_map.get(int(aid), 0) for aid in cm.values())
    if total <= 0:
        z_qids.add(qid)

z_s_c = sum(1 for r in recs if int(r["QuestionId"]) in z_qids and r.get("correct"))
z_s_t = sum(1 for r in recs if int(r["QuestionId"]) in z_qids and r.get("status") == "ok")
print(f"零票: student_acc={z_s_c/z_s_t:.4f} (n={z_s_t})" if z_s_t else "零票: n=0")
