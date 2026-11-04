import json
with open("/root/autodl-tmp/val_payloads.jsonl") as f:
    p = json.loads(f.readline())
print("qid:", p["QuestionId"], "gold:", p["gold_letter"], "accepted:", p.get("accepted"))
print("user type:", type(p["user"]).__name__, "len:", len(p["user"]) if isinstance(p["user"], str) else "n/a")
# user might be a string with question + answers
u = p["user"]
if isinstance(u, str):
    print("--- user head ---")
    print(u[:1500])
elif isinstance(u, dict):
    print("user keys:", list(u.keys()))
print("\ncand_map:", p["cand_map"])
