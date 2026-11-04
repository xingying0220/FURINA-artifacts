import json

with open("/root/autodl-tmp/test_payloads.jsonl") as f:
    test_ids = set()
    n = 0
    gold_ok = 0
    for line in f:
        r = json.loads(line)
        test_ids.add(int(r["QuestionId"]))
        if r.get("gold_letter"):
            gold_ok += 1
        n += 1

train_ids = set()
with open("/root/autodl-tmp/teacher_payloads.jsonl") as f:
    for line in f:
        train_ids.add(int(json.loads(line)["QuestionId"]))
val_ids = set()
with open("/root/autodl-tmp/val_payloads.jsonl") as f:
    for line in f:
        val_ids.add(int(json.loads(line)["QuestionId"]))

print(f"test_payloads: n={n} with_gold={gold_ok}")
print(f"overlap train: {len(test_ids & train_ids)}")
print(f"overlap val: {len(test_ids & val_ids)}")
import hashlib
h = hashlib.md5(open("/root/autodl-tmp/test_payloads.jsonl", "rb").read()).hexdigest()
print(f"md5 lock: {h}")
