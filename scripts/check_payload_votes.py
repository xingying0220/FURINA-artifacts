import json

# Check payload structure for vote count fields
with open("/root/autodl-tmp/teacher_payloads.jsonl") as f:
    for i, line in enumerate(f):
        if i >= 1:
            break
        r = json.loads(line)
        # Print all top-level keys
        print("Keys:", list(r.keys()))
        # Print user text (truncated) to see if votes are mentioned
        user = r.get("user", "")
        print(f"\nuser text (first 2000 chars):\n{user[:2000]}")
        # Check if there's a votes field or similar
        for k in r:
            if "vote" in k.lower() or "score" in k.lower() or "count" in k.lower():
                print(f"\n{k}: {r[k]}")
