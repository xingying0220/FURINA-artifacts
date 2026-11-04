import json, re

print("==== best_crowd_case.json ====")
print(open("/root/autodl-tmp/best_crowd_case.json").read()[:3500])

print("==== votes in val_payloads? ====")
with open("/root/autodl-tmp/val_payloads.jsonl") as f:
    d = json.loads(f.readline())
u = d["user"]
i = u.find("[Candidate A]")
print(u[i:i+600])
print("...")
print("has 'votes' word:", "votes" in u.lower())
for m in re.finditer(r"\((\d+) votes\)|(\d+) votes", u):
    print("votehit:", m.group(0))
    break

import os
print("==== data dir ====")
for fn in sorted(os.listdir("/root/autodl-tmp/data"))[:40]:
    print(" ", fn)
