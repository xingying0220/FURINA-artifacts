import json, pandas as pd

# Load score map
score_map = {}
for pq in ["/root/autodl-tmp/data/2024.parquet",
           "/root/autodl-tmp/data/2025.parquet",
           "/root/autodl-tmp/data/2026.parquet"]:
    df = pd.read_parquet(pq, columns=["Id", "Score"])
    for _, row in df.iterrows():
        score_map[int(row["Id"])] = int(row["Score"])

# Load payloads
qid2payload = {}
with open("/root/autodl-tmp/teacher_payloads.jsonl", encoding="utf-8") as f:
    for line in f:
        r = json.loads(line)
        qid2payload[int(r["QuestionId"])] = r

# Load first 200 ok trajectories
items = []
with open("/root/autodl-tmp/teacher_trajectories_t3_retrieval.jsonl", encoding="utf-8") as f:
    for line in f:
        if len(items) >= 200:
            break
        r = json.loads(line)
        if r.get("status") != "ok":
            continue
        items.append(r)

correct = 0
total = 0
zero_vote = 0

for r in items:
    qid = int(r["QuestionId"])
    payload = qid2payload.get(qid)
    if not payload:
        continue
    gold = r.get("gold_letter")
    cand_map = payload.get("cand_map", {})

    # Vote baseline: pick candidate with highest score
    best_cand = None
    best_score = -999
    for cand, aid in cand_map.items():
        s = score_map.get(int(aid), 0)
        if s > best_score:
            best_score = s
            best_cand = cand

    if best_score == 0:
        zero_vote += 1

    total += 1
    if best_cand == gold:
        correct += 1

print(f"Vote baseline on first 200: {correct}/{total} = {correct/total:.4f}")
print(f"Zero-vote questions: {zero_vote}/{total}")
print(f"Excluding zero-vote: {correct}/{total-zero_vote} = {correct/max(total-zero_vote,1):.4f}")
