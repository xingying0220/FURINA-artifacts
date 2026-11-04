import json
with open("/root/autodl-tmp/teacher_payloads.jsonl") as f:
    r = json.loads(f.readline())
    print("cand_map:", r.get("cand_map"))
    print("gold_letter:", r.get("gold_letter"))
    print("accepted:", r.get("accepted"))
    # user text might contain vote info
    u = r.get("user", "")
    # search for vote/score patterns
    lines = u.split("\n")
    for i, line in enumerate(lines[:30]):
        if "vote" in line.lower() or "score" in line.lower() or "upvote" in line.lower():
            print(f"  line{i}: {line[:150]}")
    # also check first few lines to see structure
    print("---first 5 lines of user---")
    for line in lines[:5]:
        print(f"  {line[:200]}")
