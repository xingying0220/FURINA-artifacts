import json, pandas as pd

# 加载 parquet
score_map = {}
for year in [2024, 2025, 2026]:
    df = pd.read_parquet(f"/root/autodl-tmp/data/{year}.parquet")
    ans = df[df["PostTypeId"] == 2]
    for _, row in ans.iterrows():
        score_map[int(row["Id"])] = int(row["Score"])

# 加载 payloads
qid2cand = {}
qid2gold = {}
with open("/root/autodl-tmp/teacher_payloads.jsonl", encoding="utf-8") as f:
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
with open("/root/autodl-tmp/student_t1_a3fix_val_results.jsonl", encoding="utf-8") as f:
    for line in f:
        try:
            r = json.loads(line)
            eval_qids.add(int(r["QuestionId"]))
        except:
            continue

# debug
sample_qid = next(iter(eval_qids))
print(f"sample eval qid={sample_qid}")
print(f"  in qid2cand: {sample_qid in qid2cand}")
if sample_qid in qid2cand:
    cm = qid2cand[sample_qid]
    print(f"  cand_map: {cm}")
    print(f"  gold: {qid2gold.get(sample_qid)}")
    for letter, aid in cm.items():
        print(f"  {letter} -> aid={aid} score={score_map.get(int(aid), 'NOT FOUND')}")

# 检查 aid 是否在 score_map
found = sum(1 for qid in eval_qids for aid in qid2cand.get(qid, {}).values() if int(aid) in score_map)
total = sum(len(qid2cand.get(qid, {})) for qid in eval_qids)
print(f"\nanswers found in score_map: {found}/{total}")
