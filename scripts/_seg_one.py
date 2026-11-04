# -*- coding: utf-8 -*-
"""单文件分段准确率：python _seg_one.py <results.jsonl>"""
import json, sys


def seg_of(votes):
    vs = list(votes.values())
    if not vs:
        return "zero"
    mx = max(vs)
    if mx == 0:
        return "zero"
    return "tied" if sum(1 for v in vs if v == mx) > 1 else "top"


rows = {}
n_all = 0
ok_all = 0
for line in open(sys.argv[1], encoding="utf-8"):
    r = json.loads(line)
    if r.get("status") != "ok" or "student_top_letter" not in r:
        continue
    seg = seg_of(r.get("votes", {}))
    ok = r["student_top_letter"] == r["gold_letter"]
    n, c = rows.get(seg, (0, 0))
    rows[seg] = (n + 1, c + ok)
    n_all += 1
    ok_all += ok

for seg in ("zero", "tied", "top"):
    n, c = rows.get(seg, (0, 0))
    print(f"{seg}: n={n} acc={c/max(n,1):.4f}")
print(f"ALL: n={n_all} acc={ok_all/max(n_all,1):.4f}")
