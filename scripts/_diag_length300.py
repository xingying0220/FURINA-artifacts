#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""全量 300 题：模型答案 vs 采纳答案的长度差，及 judge 分数的长度相关性。"""
import json, os, statistics, math
B = "/root/autodl-tmp/a5gen"
recs = [json.loads(l) for l in open(os.path.join(B, "records_expand300.jsonl"), encoding="utf-8") if l.strip()]
gates = {}
for l in open(os.path.join(B, "gates_expand300.jsonl"), encoding="utf-8"):
    if l.strip():
        g = json.loads(l)
        gates[str(g["QuestionId"])] = g.get("scores") or {}
stu = [len(r["draft"].strip()) for r in recs]
gld = [len(r["target"].strip()) for r in recs]
print(f"n={len(recs)}")
print(f"draft  chars: mean {statistics.mean(stu):.0f} median {statistics.median(stu):.0f} p90 {sorted(stu)[int(.9*len(stu))]}")
print(f"accepted chars: mean {statistics.mean(gld):.0f} median {statistics.median(gld):.0f} p90 {sorted(gld)[int(.9*len(gld))]}")
print(f"draft longer: {100*sum(1 for a,b in zip(stu,gld) if a>b)/len(recs):.0f}%  >2x: {100*sum(1 for a,b in zip(stu,gld) if a>2*b)/len(recs):.0f}%")
rat = [a/b for a, b in zip(stu, gld) if b > 0]
print(f"ratio median {statistics.median(rat):.2f} mean {statistics.mean(rat):.2f}")

def pearson(x, y):
    mx, my = statistics.mean(x), statistics.mean(y)
    den = math.sqrt(sum((a-mx)**2 for a in x) * sum((b-my)**2 for b in y))
    return sum((a-mx)*(b-my) for a,b in zip(x,y))/den if den else float("nan")

s1 = [gates[str(r["QuestionId"])].get("s1_single") for r in recs if str(r["QuestionId"]) in gates]
s0 = [gates[str(r["QuestionId"])].get("s0_gold") for r in recs if str(r["QuestionId"]) in gates]
ok = [i for i,(a,b) in enumerate(zip(s1,s0)) if a is not None and b is not None]
print(f"\nPearson(len(draft), s1)={pearson([stu[i] for i in ok],[s1[i] for i in ok]):+.3f}  "
      f"(len(accepted), s0)={pearson([gld[i] for i in ok],[s0[i] for i in ok]):+.3f}")
print(f"mean s1={statistics.mean([s1[i] for i in ok]):.2f} s0={statistics.mean([s0[i] for i in ok]):.2f} gap={statistics.mean([s1[i]-s0[i] for i in ok]):+.3f}")
