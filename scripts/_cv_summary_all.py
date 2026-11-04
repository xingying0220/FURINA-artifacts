#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""CV 消融全格准确率汇总（读 ablation/student_cv*.jsonl，口径与报告一致：
acc_ok = status=ok 行中 correct 比例；acc_all = 全行 correct 比例兜底口径）"""
import json, glob, os

for f in sorted(glob.glob("/root/autodl-tmp/ablation/student_cv*.jsonl")):
    rows = []
    for l in open(f, encoding="utf-8"):
        l = l.strip()
        if l:
            try:
                rows.append(json.loads(l))
            except Exception:
                pass
    ok = [r for r in rows if r.get("status") == "ok"]
    ncor_ok = sum(1 for r in ok if r.get("correct"))
    ncor_all = sum(1 for r in rows if r.get("correct"))
    dis = sum(1 for r in rows if r.get("disputed"))
    # 分歧子集：学生选择与票数 top 不一致
    disvote = [r for r in ok if r.get("vote_top_letter")
               and r.get("student_top_letter") != r["vote_top_letter"]]
    dv_s = sum(1 for r in disvote if r.get("correct"))
    dv_v = sum(1 for r in disvote if r.get("vote_top_letter") == r.get("gold_letter"))
    print(f"{os.path.basename(f):42s} n={len(rows):4d} ok={len(ok):4d} "
          f"acc_ok={ncor_ok/max(len(ok),1):.4f} acc_all={ncor_all/max(len(rows),1):.4f} "
          f"disputed={dis/max(len(rows),1):.3f} "
          f"分歧={len(disvote)}(S {dv_s}/{len(disvote)} V {dv_v}/{len(disvote)})"
          if disvote else
          f"{os.path.basename(f):42s} n={len(rows):4d} ok={len(ok):4d} "
          f"acc_ok={ncor_ok/max(len(ok),1):.4f} acc_all={ncor_all/max(len(rows),1):.4f} "
          f"disputed={dis/max(len(rows),1):.3f}")
