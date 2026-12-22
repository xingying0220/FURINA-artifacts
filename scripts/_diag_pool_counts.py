#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""核对论文中三个池大小：学生对且票王错 / 学生错且票王对 / 生成侧 s1>s0。"""
import json

res = {}
for line in open("/root/autodl-tmp/student_combo_test_results.jsonl", encoding="utf-8"):
    if line.strip():
        r = json.loads(line)
        res[str(r["QuestionId"])] = r

ok = [r for r in res.values() if r.get("status") == "ok"]
A = [r for r in ok if r["student_top_letter"] == r["gold_letter"]
     and r.get("vote_top_letter") != r["gold_letter"]]
B = [r for r in ok if r["student_top_letter"] != r["gold_letter"]
     and r.get("vote_top_letter") == r["gold_letter"]]
C = 0
tot = 0
for line in open("/root/autodl-tmp/a4gen/gates_expand300.jsonl", encoding="utf-8"):
    g = json.loads(line)
    sc = g.get("scores") or {}
    s1, s0 = sc.get("s1_single"), sc.get("s0_gold")
    if s1 is None or s0 is None:
        continue
    tot += 1
    C += int(s1 > s0)

print(f"ok={len(ok)} A(student right / votes wrong)={len(A)} "
      f"B(student wrong / votes right)={len(B)} C(s1>s0)={C}/{tot}")
