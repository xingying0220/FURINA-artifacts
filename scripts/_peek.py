# -*- coding: utf-8 -*-
import json
for name in ["student_woA4", "student_full_single"]:
    p = f"/root/autodl-tmp/ablation/{name}.jsonl"
    n_ok = 0
    keys = None
    for line in open(p, encoding="utf-8"):
        r = json.loads(line)
        if keys is None:
            keys = sorted(r.keys())
        if r.get("status") == "ok":
            n_ok += 1
        if n_ok >= 1 and keys:
            break
    print(name, "keys:", keys)
    # 统计 status=ok 且含 student_top_letter 的行数
    n = 0
    for line in open(p, encoding="utf-8"):
        r = json.loads(line)
        if r.get("status") == "ok" and "student_top_letter" in r:
            n += 1
    print(name, "rows with status=ok + student_top_letter:", n)
