# -*- coding: utf-8 -*-
import json, sys

path = sys.argv[1] if len(sys.argv) > 1 else "/root/autodl-tmp/tool_cache_dbg.jsonl"
for line in open(path, encoding="utf-8"):
    r = json.loads(line)
    for letter, c in r["candidates"].items():
        for bi, b in enumerate(c["blocks"], 1):
            if b["status"] != "defects":
                continue
            print(f"Q{r['QuestionId']} cand {letter} block#{bi} lang={b['lang']} "
                  f"lines={b['n_lines']}")
            for f in b["findings"]:
                print(f"   [{f['tool']}] L{f['line']}: {f['message']}")
                print(f"      | {f['evidence']}")
            print()
