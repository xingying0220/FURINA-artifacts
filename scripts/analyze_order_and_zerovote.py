import json, random, pandas as pd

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

# Load all ok trajectories
all_items = []
with open("/root/autodl-tmp/teacher_trajectories_t3_retrieval.jsonl", encoding="utf-8") as f:
    for line in f:
        r = json.loads(line)
        if r.get("status") != "ok":
            continue
        qid = int(r["QuestionId"])
        payload = qid2payload.get(qid)
        if not payload:
            continue
        all_items.append((qid, payload, r))

print(f"Total ok: {len(all_items)}")

# 1. Check ordering: is it by QuestionId?
qids = [qid for qid, _, _ in all_items]
print(f"\n=== Ordering ===")
print(f"First 5 QIDs: {qids[:5]}")
print(f"Last 5 QIDs: {qids[-5:]}")
print(f"Sorted ascending? {qids == sorted(qids)}")

# 2. Check if first 200 are from earlier time period (smaller QID = older)
# SO QuestionId is sequential by creation time
first_200_qids = [qid for qid, _, _ in all_items[:200]]
last_200_qids = [qid for qid, _, _ in all_items[-200:]]
print(f"\nFirst 200 QID range: {min(first_200_qids)} - {max(first_200_qids)}")
print(f"Last 200 QID range: {min(last_200_qids)} - {max(last_200_qids)}")

# 3. Compute accuracy for first 200, last 200, and random 200
def compute_acc(items):
    correct = 0
    total = 0
    for qid, payload, r in items:
        t = r.get("trajectory", {})
        ranking = t.get("ranking", [])
        gold = r.get("gold_letter")
        if not ranking or not gold:
            continue
        top1 = ranking[0].get("candidate", "") if isinstance(ranking[0], dict) else ranking[0]
        total += 1
        if top1 == gold:
            correct += 1
    return correct, total, correct / total if total else 0

def compute_vote_acc(items):
    correct = 0
    total = 0
    zero_vote = 0
    zero_correct = 0
    nonzero_correct = 0
    nonzero_total = 0
    for qid, payload, r in items:
        gold = r.get("gold_letter")
        cand_map = payload.get("cand_map", {})
        best_cand = None
        best_score = -999
        for cand, aid in cand_map.items():
            s = score_map.get(int(aid), 0)
            if s > best_score:
                best_score = s
                best_cand = cand
        total += 1
        if best_score == 0:
            zero_vote += 1
            # zero-vote: random pick
            if best_cand == gold:
                zero_correct += 1
        else:
            nonzero_total += 1
            if best_cand == gold:
                nonzero_correct += 1
    return (correct, total, correct / total if total else 0,
            zero_vote, zero_correct, zero_correct / max(zero_vote, 1),
            nonzero_correct, nonzero_total, nonzero_correct / max(nonzero_total, 1))

# Teacher accuracy by position
c1, t1, a1 = compute_acc(all_items[:200])
c2, t2, a2 = compute_acc(all_items[-200:])
random.seed(42)
rand200 = random.sample(all_items, 200)
c3, t3, a3 = compute_acc(rand200)
print(f"\n=== Teacher A4 accuracy by position ===")
print(f"First 200: {c1}/{t1} = {a1:.4f}")
print(f"Last 200:  {c2}/{t2} = {a2:.4f}")
print(f"Random 200 (seed=42): {c3}/{t3} = {a3:.4f}")
print(f"Full {len(all_items)}: ", end="")
c_full, t_full, a_full = compute_acc(all_items)
print(f"{c_full}/{t_full} = {a_full:.4f}")

# Vote baseline by position
print(f"\n=== Vote baseline by position ===")
vc1, vt1, va1, zv1, zc1, za1, nzc1, nzt1, nza1 = compute_vote_acc(all_items[:200])
print(f"First 200: vote={va1:.4f} zero_vote={zv1} zero_acc={za1:.4f} nonzero_acc={nza1:.4f}")
vc3, vt3, va3, zv3, zc3, za3, nzc3, nzt3, nza3 = compute_vote_acc(rand200)
print(f"Random 200: vote={va3:.4f} zero_vote={zv3} zero_acc={za3:.4f} nonzero_acc={nza3:.4f}")
vc_full, vt_full, va_full, zv_full, zc_full, za_full, nzc_full, nzt_full, nza_full = compute_vote_acc(all_items)
print(f"Full: vote={va_full:.4f} zero_vote={zv_full} zero_acc={za_full:.4f} nonzero_acc={nza_full:.4f}")

# Zero-vote analysis on full set: teacher vs vote
print(f"\n=== Zero-vote questions (full set) ===")
zv_items = [(qid, payload, r) for qid, payload, r in all_items
            if all(score_map.get(int(aid), 0) == 0 for aid in payload.get("cand_map", {}).values())]
zc, zt, za = compute_acc(zv_items)
print(f"Zero-vote questions: {len(zv_items)}")
print(f"Teacher acc on zero-vote: {zc}/{zt} = {za:.4f}")
print(f"Vote acc on zero-vote: ~0.50 (random, all zero)")

# Non-zero vote questions
nz_items = [(qid, payload, r) for qid, payload, r in all_items
            if not all(score_map.get(int(aid), 0) == 0 for aid in payload.get("cand_map", {}).values())]
nzc, nzt, nza = compute_acc(nz_items)
print(f"\nNon-zero-vote questions: {len(nz_items)}")
print(f"Teacher acc on non-zero: {nzc}/{nzt} = {nza:.4f}")
print(f"Vote acc on non-zero: {nzc_full}/{nzt_full} = {nza_full:.4f}")
