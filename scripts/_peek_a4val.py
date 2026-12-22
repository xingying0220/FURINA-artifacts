# -*- coding: utf-8 -*-
import json
p = "/root/autodl-tmp/sft_data_a5/A5_val.jsonl"
r = json.loads(open(p, encoding="utf-8").readline())
print("KEYS:", list(r.keys()))
for k, v in r.items():
    s = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
    print(f"--- {k} ({type(v).__name__}, {len(s)} chars):")
    print(s[:600])
