# -*- coding: utf-8 -*-
"""打印 tool_cache 中 defects 块在 payload 里的完整代码，人工审计用。
用法: python _show_defect_blocks.py <payload.jsonl> <tool_cache.jsonl> [--snippet-lang L]
"""
import json, sys
from collections import Counter

sys.path.insert(0, "/root/autodl-tmp/scripts")
import importlib.util
spec = importlib.util.spec_from_file_location("tc", "/root/autodl-tmp/scripts/a2_toolcheck.py")
tc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tc)

payloads, cache = sys.argv[1], sys.argv[2]
pay = {}
for line in open(payloads, encoding="utf-8"):
    r = json.loads(line)
    pay[str(r["QuestionId"])] = r
n_show = 0
for line in open(cache, encoding="utf-8"):
    r = json.loads(line)
    p = pay.get(str(r["QuestionId"]))
    if p is None:
        continue
    cands = dict(tc.split_candidates(p["user"]))
    for letter, c in r["candidates"].items():
        user_c = cands.get(letter, "")
        blocks = tc.extract_blocks(user_c)
        for bi, b in enumerate(c["blocks"], 1):
            if b["status"] != "defects":
                continue
            n_show += 1
            code = blocks[bi - 1][1] if bi - 1 < len(blocks) else ""
            print(f"===== Q{r['QuestionId']} cand {letter} block#{bi} "
                  f"lang={b['lang']} lines={b['n_lines']} =====")
            for i, ln in enumerate(code.splitlines(), 1):
                mark = ">>" if any(f["line"] == i for f in b["findings"]) else "  "
                print(f"{mark}{i:3d}| {ln}")
            print()
print(f"total defect blocks: {n_show}")
