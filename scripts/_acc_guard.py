# -*- coding: utf-8 -*-
import json, glob, os
for p in sorted(glob.glob("/root/autodl-tmp/ablation/student_guard_a3route.jsonl")):
    rs = [json.loads(l) for l in open(p)]
    n = len(rs)
    ok = sum(1 for r in rs if r.get("student_top_letter") == r.get("gold_letter"))
    print(f"{os.path.basename(p)}: n={n} acc={ok/n:.4f}")
