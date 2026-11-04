import json
import pandas as pd

BASE = "/root/autodl-tmp"

# 1. 票数
score = {}
for y in (2024, 2025, 2026):
    df = pd.read_parquet(f"{BASE}/data/{y}.parquet", columns=["Id", "Score"])
    score.update(dict(zip(df["Id"].tolist(), df["Score"].tolist())))
print("score map:", len(score))

# 2. payloads
payload = {}
with open(f"{BASE}/val_payloads.jsonl") as f:
    for line in f:
        r = json.loads(line)
        payload[str(r["QuestionId"])] = r

def vote_info(qid, cand_map):
    votes = {}
    for letter, aid in cand_map.items():
        try:
            aid_i = int(aid)
        except Exception:
            aid_i = aid
        votes[letter] = int(score.get(aid_i, 0))
    top = max(votes.values()) if votes else 0
    ordered = sorted(votes.values(), reverse=True)
    second = ordered[1] if len(ordered) > 1 else 0
    total = sum(max(v, 0) for v in votes.values())
    margin = (top - second) / max(total, 1)
    top_letters = [l for l, v in votes.items() if v == top]
    return votes, margin, top_letters[0] if top_letters else None

def analyze(res_path, name):
    rows = {}
    with open(res_path) as f:
        for line in f:
            r = json.loads(line)
            rows[str(r["QuestionId"])] = r

    buckets = {"m0 (<0.15)": [0, 0, 0], "m1 [0.15,0.3)": [0, 0, 0], "m2 [0.3,0.4)": [0, 0, 0], "m3 >=0.4": [0, 0, 0]}
    overall_c = overall_n = 0
    follow_c = follow_n = 0          # 跟票时正确率
    agree_top = 0                    # 学生top1 == 票数top1
    n_join = 0
    for qid, r in rows.items():
        p = payload.get(qid)
        if not p:
            continue
        cand_map = p.get("cand_map") or {}
        votes, margin, vtop = vote_info(qid, cand_map)
        if vtop is None:
            continue
        n_join += 1
        gold = r.get("gold_letter")
        top = r.get("student_top_letter")
        ok = top == gold
        overall_c += ok
        overall_n += 1
        if top == vtop:
            agree_top += 1
            follow_c += ok
            follow_n += 1
        if margin < 0.15:
            b = "m0 (<0.15)"
        elif margin < 0.3:
            b = "m1 [0.15,0.3)"
        elif margin < 0.4:
            b = "m2 [0.3,0.4)"
        else:
            b = "m3 >=0.4"
        buckets[b][0] += ok
        buckets[b][1] += 1
        buckets[b][2] += (top == vtop)

    print(f"\n=== {name} ===")
    print(f"overall acc={overall_c/overall_n:.4f} ({overall_c}/{overall_n})")
    print(f"agree with vote-top1: {agree_top/n_join:.4f}; when-follow acc={follow_c/max(follow_n,1):.4f} ({follow_n} cases)")
    for b, (c, n, ag) in buckets.items():
        print(f"  {b}: n={n} acc={c/max(n,1):.3f} vote-agree={ag/max(n,1):.3f}")

analyze(f"{BASE}/student_t3ret_retrieval_val_results.jsonl", "BASELINE t3ret (old prompt+old LoRA)")
analyze(f"{BASE}/student_A4v2_dev_results.jsonl", "A4_v2 (new prompt+new A4 LoRA)")

# 纯票数基线（用同一批 join）
c = n = 0
for qid, p in payload.items():
    cand_map = p.get("cand_map") or {}
    votes, margin, vtop = vote_info(qid, cand_map)
    if vtop is None:
        continue
    n += 1
    c += vtop == p.get("gold_letter")
print(f"\nVOTE-ONLY acc={c/n:.4f} ({c}/{n})")
