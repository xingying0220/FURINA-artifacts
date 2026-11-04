import json
with open("/root/autodl-tmp/teacher_payloads.jsonl") as f:
    r = json.loads(f.readline())
print("keys:", list(r.keys()))
print("---")
print("user_text (first 1500 chars):")
print(r["user"][:1500])
