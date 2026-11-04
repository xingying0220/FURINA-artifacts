import json

# Check no-retrieval trajectory samples
print("=== No retrieval ===")
with open("/root/autodl-tmp/teacher_trajectories_t3.jsonl") as f:
    for i, line in enumerate(f):
        if i >= 5:
            break
        r = json.loads(line)
        t = r.get("trajectory", {})
        ranking = t.get("ranking", [])
        gold = r.get("gold_letter")
        top1 = ranking[0].get("candidate", "") if ranking and isinstance(ranking[0], dict) else (ranking[0] if ranking else "")
        print(f"Q{r.get('QuestionId')} gold={gold} top1={top1} match={top1==gold}")

# Check retrieval trajectory samples
print("\n=== With retrieval ===")
with open("/root/autodl-tmp/teacher_trajectories_t3_retrieval.jsonl") as f:
    for i, line in enumerate(f):
        if i >= 5:
            break
        r = json.loads(line)
        t = r.get("trajectory", {})
        ranking = t.get("ranking", [])
        gold = r.get("gold_letter")
        top1 = ranking[0].get("candidate", "") if ranking and isinstance(ranking[0], dict) else (ranking[0] if ranking else "")
        print(f"Q{r.get('QuestionId')} gold={gold} top1={top1} match={top1==gold}")
