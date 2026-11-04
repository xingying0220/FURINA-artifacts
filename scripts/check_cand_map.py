import json

# Check cand_map and accepted fields
with open("/root/autodl-tmp/teacher_payloads.jsonl") as f:
    for i, line in enumerate(f):
        if i >= 3:
            break
        r = json.loads(line)
        print(f"Q{r['QuestionId']}:")
        print(f"  cand_map: {r.get('cand_map')}")
        print(f"  accepted: {r.get('accepted')}")
        print(f"  gold_letter: {r.get('gold_letter')}")
        print()
