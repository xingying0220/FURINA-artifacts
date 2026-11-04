import json
with open("/root/autodl-tmp/teacher_payloads.jsonl") as f:
    r = json.loads(f.readline())
    print("keys:", list(r.keys()))
    if "candidates" in r:
        c = r["candidates"][0]
        if isinstance(c, dict):
            print("candidate keys:", list(c.keys()))
        else:
            print("candidate type:", type(c))
    # check for vote-related fields
    for k in r:
        if "vote" in k.lower() or "score" in k.lower():
            print(f"  {k}: {r[k]}")
