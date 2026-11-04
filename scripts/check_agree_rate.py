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

# 分类：zero_vote / tied_vote / clear_winner（票数唯一最高）
zero_vote = 0
zero_agree = 0  # zero-vote 中 gold=A
tied_vote = 0   # 非零票但有并列最高
tied_agree = 0  # tied 中 tie-break 选 A 命中
clear_winner = 0
clear_agree = 0  # 唯一最高票 == accepted
clear_disagree = 0
total = 0

with open("/root/autodl-tmp/teacher_trajectories_t3_retrieval.jsonl", encoding="utf-8") as f:
    for line in f:
        r = json.loads(line)
        if r.get("status") != "ok":
            continue
        qid = int(r["QuestionId"])
        payload = qid2payload.get(qid)
        if not payload:
            continue
        gold = r.get("gold_letter")
        cand_map = payload.get("cand_map", {})

        # 收集所有候选的票数
        scores = [(c, score_map.get(int(aid), 0)) for c, aid in cand_map.items()]
        max_score = max(s for _, s in scores)
        top_count = sum(1 for _, s in scores if s == max_score)
        best_cand = sorted([c for c, s in scores if s == max_score])[0]  # tie-break: 字母序

        total += 1
        if max_score == 0:
            zero_vote += 1
            if gold == "A":
                zero_agree += 1
        elif top_count > 1:
            tied_vote += 1
            if best_cand == gold:
                tied_agree += 1
        else:
            clear_winner += 1
            if best_cand == gold:
                clear_agree += 1
            else:
                clear_disagree += 1

print(f"Total: {total}")
print()
print(f"=== 票数完全失效：零票题 ===")
print(f"  Count: {zero_vote} ({zero_vote/total*100:.1f}%)")
print(f"  Tie-break 命中 (gold=A): {zero_agree} ({zero_agree/max(zero_vote,1)*100:.1f}%)")
print()
print(f"=== 票数部分失效：同票题（非零但有并列最高）===")
print(f"  Count: {tied_vote} ({tied_vote/total*100:.1f}%)")
print(f"  Tie-break 命中: {tied_agree} ({tied_agree/max(tied_vote,1)*100:.1f}%)")
print()
print(f"=== 票数有指向：唯一最高票 ===")
print(f"  Count: {clear_winner} ({clear_winner/total*100:.1f}%)")
print(f"  Accepted=最高票 (命中): {clear_agree} ({clear_agree/max(clear_winner,1)*100:.1f}%)")
print(f"  Accepted!=最高票 (反向): {clear_disagree} ({clear_disagree/max(clear_winner,1)*100:.1f}%)")
print()
unreliable = zero_vote + tied_vote
print(f"=== 票数失效合计（零票+同票）===")
print(f"  Count: {unreliable} ({unreliable/total*100:.1f}%)")
print(f"  Tie-break 命中: {zero_agree + tied_agree} ({(zero_agree+tied_agree)/max(unreliable,1)*100:.1f}%)")
print()
print(f"=== 总票数基线 acc ===")
total_correct = zero_agree + tied_agree + clear_agree
print(f"  = ({zero_agree} + {tied_agree} + {clear_agree}) / {total}")
print(f"  = {total_correct/total:.4f}")
