# -*- coding: utf-8 -*-
import json, re
from collections import Counter

TAG = re.compile(r"^Tags:\s*(.*)$", re.M)
tag_cnt = Counter()
n = 0
for line in open("/root/autodl-tmp/val_payloads.jsonl", encoding="utf-8"):
    r = json.loads(line)
    m = TAG.search(r["user"])
    n += 1
    if m:
        for t in re.findall(r"<([^>]+)>", m.group(1)):
            tag_cnt[t.lower()] += 1
print(f"n={n}  unique tags={len(tag_cnt)}")
print("top30 tags:")
for t, c in tag_cnt.most_common(30):
    print(f"  {t:25s} {c}")
