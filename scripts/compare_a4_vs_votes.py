import json, pandas as pd

score_map = {}
for pq in ["/root/autodl-tmp/data/2024.parquet",
           "/root/autodl-tmp/data/2025.parquet",
           "/root/autodl-tmp/data/2026.parquet"]:
    df = pd.read_parquet(pq, columns=["Id", "Score"])
    for _, row in df.iterrows():
        score_map[int(row["Id"])] = int(row["Score"])

qid2payload = {}
with open("/root/autodl-tmp/teacher_payloads.jsonl", encoding="utf-8") as f:
    for line in f:
        r = json.loads(line)
        qid2payload[int(r["QuestionId"])] = r

scn = {
    "zero_vote":    {"a4": [0, 0], "vote": [0, 0]},
    "tied_vote":    {"a4": [0, 0], "vote": [0, 0]},
    "clear_correct":{"a4": [0, 0], "vote": [0, 0]},
    "clear_wrong":  {"a4": [0, 0], "vote": [0, 0]},
    "unknown":      {"a4": [0, 0], "vote": [0, 0]},  # payload 缺失，用 zero_vote 兜底
}
total_a4 = [0, 0]
total_vote = [0, 0]

with open("/root/autodl-tmp/a4_votes_full_results.jsonl", encoding="utf-8") as f:
    for line in f:
        r = json.loads(line)
        qid = int(r["qid"])
        gold = r["gold"]
        a4_top1 = r["top1"]
        vote_top1 = r["vote_top1"]
        a4_correct = r.get("correct", False)
        vote_correct = r.get("vote_correct", False)

        payload = qid2payload.get(qid)
        cand_map = payload.get("cand_map", {}) if payload else {}

        if not cand_map:
            # 没法重算 tied，用脚本自带的 zero_vote 兜底
            if r.get("zero_vote"):
                key = "zero_vote"
            else:
                key = "unknown"
        else:
            scores = [(c, score_map.get(int(aid), 0)) for c, aid in cand_map.items()]
            max_score = max(s for _, s in scores)
            top_count = sum(1 for _, s in scores if s == max_score)
            if max_score == 0:
                key = "zero_vote"
            elif top_count > 1:
                key = "tied_vote"
            elif vote_top1 == gold:
                key = "clear_correct"
            else:
                key = "clear_wrong"

        scn[key]["a4"][1] += 1
        scn[key]["vote"][1] += 1
        if a4_correct:
            scn[key]["a4"][0] += 1
        if vote_correct:
            scn[key]["vote"][0] += 1

        total_a4[1] += 1
        total_vote[1] += 1
        if a4_correct:
            total_a4[0] += 1
        if vote_correct:
            total_vote[0] += 1

print(f"=== 全量 {total_a4[1]} 题（三段式）===")
print()
print(f"{'场景':<16} {'题数':>6} {'占比':>7} | {'A4 acc':>8} {'Vote acc':>9} {'Δ':>8}")
print("-" * 72)

# 三段式：零票 + 同票 + 票数有指向（合并命中+反向）
seg = [
    ("零票题",         scn["zero_vote"]),
    ("同票题",         scn["tied_vote"]),
    ("票数有指向",     {"a4": [scn["clear_correct"]["a4"][0] + scn["clear_wrong"]["a4"][0],
                                scn["clear_correct"]["a4"][1] + scn["clear_wrong"]["a4"][1]],
                        "vote": [scn["clear_correct"]["vote"][0] + scn["clear_wrong"]["vote"][0],
                                 scn["clear_correct"]["vote"][1] + scn["clear_wrong"]["vote"][1]]}),
]
for label, d in seg:
    n = d["a4"][1]
    if n == 0:
        continue
    pct = n / total_a4[1] * 100
    a4_acc = d["a4"][0] / n
    vote_acc = d["vote"][0] / n
    delta = a4_acc - vote_acc
    print(f"{label:<16} {n:>6} {pct:>6.1f}% | {a4_acc:>8.4f} {vote_acc:>9.4f} {delta:>+8.4f}")

print("-" * 72)
a4_total = total_a4[0] / total_a4[1]
vote_total = total_vote[0] / total_vote[1]
print(f"{'总计':<16} {total_a4[1]:>6} {100.0:>6.1f}% | {a4_total:>8.4f} {vote_total:>9.4f} {a4_total-vote_total:>+8.4f}")

# 票数失效合计
unreliable_n = scn["zero_vote"]["a4"][1] + scn["tied_vote"]["a4"][1]
if unreliable_n > 0:
    unreliable_a4 = (scn["zero_vote"]["a4"][0] + scn["tied_vote"]["a4"][0]) / unreliable_n
    unreliable_vote = (scn["zero_vote"]["vote"][0] + scn["tied_vote"]["vote"][0]) / unreliable_n
    print()
    print(f"=== 票数失效合计（零票+同票，{unreliable_n} 题，{unreliable_n/total_a4[1]*100:.1f}%）===")
    print(f"  A4:   {unreliable_a4:.4f}")
    print(f"  Vote: {unreliable_vote:.4f}")
    print(f"  Δ:    {unreliable_a4-unreliable_vote:+.4f} ({(unreliable_a4-unreliable_vote)*100:+.1f}pp)")
