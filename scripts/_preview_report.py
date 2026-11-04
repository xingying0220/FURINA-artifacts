# -*- coding: utf-8 -*-
import json, sys
sys.path.insert(0, "/root/autodl-tmp/scripts")
import a2_toolcheck as tc

path = sys.argv[1] if len(sys.argv) > 1 else "/root/autodl-tmp/tool_cache_val.jsonl"
shown = 0
for line in open(path, encoding="utf-8"):
    r = json.loads(line)
    vers = {c["verdict"] for c in r["candidates"].values()}
    if "static_defect" in vers:
        print(tc.render_report(r))
        print("=" * 70)
        shown += 1
        if shown >= 2:
            break
