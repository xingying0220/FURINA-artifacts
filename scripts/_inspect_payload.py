# -*- coding: utf-8 -*-
import json

r = json.loads(open("/root/autodl-tmp/val_payloads.jsonl", encoding="utf-8").readline())
print("PAYLOAD KEYS:", list(r.keys()))
u = r.get("user", "")
print("user len:", len(u))
print(u[:2000])
print("\n\n=== other fields ===")
for k, v in r.items():
    if k == "user":
        continue
    s = json.dumps(v, ensure_ascii=False)
    print(k, "=", s[:300])
