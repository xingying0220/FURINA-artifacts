# -*- coding: utf-8 -*-
"""检验: 按分段路由 A3 影响 (低信号段开A3, 强共识段关A3) 的零成本上界
对比 ablation/student_full_single.jsonl (含A3) vs student_woA3.jsonl (去A3)
"""
import json

BASE = "/root/autodl-tmp/ablation"
F_ON = f"{BASE}/student_full_single.jsonl"
F_OFF = f"{BASE}/student_woA3.jsonl"


def load(p):
    m = {}
    for line in open(p, encoding="utf-8"):
        r = json.loads(line)
        if r.get("status") == "ok" and "student_top_letter" in r:
            m[r["QuestionId"]] = r
    return m


def seg_of(r):
    vs = list((r.get("votes") or {}).values())
    if not vs or max(vs) == 0:
        return "zero"
    return "tied" if sum(1 for v in vs if v == max(vs)) > 1 else "top"


on = load(F_ON)
off = load(F_OFF)
qids = [q for q in on if q in off]
print(f"common n={len(qids)}")

segs = ["zero", "tied", "top"]
print("\n| 分段 | n | 含A3 | 去A3 | 谁赢 |")
print("|---|---|---|---|---|")
tot_on = tot_off = tot_hy = 0
for s in segs:
    ids = [q for q in qids if seg_of(on[q]) == s]
    a_on = sum(1 for q in ids if on[q]["student_top_letter"] == on[q]["gold_letter"]) / len(ids)
    a_off = sum(1 for q in ids if off[q]["student_top_letter"] == off[q]["gold_letter"]) / len(ids)
    win = "A3" if a_on > a_off else ("noA3" if a_off > a_on else "tie")
    tot_on += sum(1 for q in ids if on[q]["student_top_letter"] == on[q]["gold_letter"])
    tot_off += sum(1 for q in ids if off[q]["student_top_letter"] == off[q]["gold_letter"])
    tot_hy += max(sum(1 for q in ids if on[q]["student_top_letter"] == on[q]["gold_letter"]),
                  sum(1 for q in ids if off[q]["student_top_letter"] == off[q]["gold_letter"]))
    print(f"| {s} | {len(ids)} | {a_on:.4f} | {a_off:.4f} | {win} |")

n = len(qids)
print(f"\n全局: 含A3={tot_on/n:.4f}  去A3={tot_off/n:.4f}  "
      f"分段路由(每段取优)={tot_hy/n:.4f} (上界, 事后挑选)")

# 按票数票差 margin 路由 (zero/tied 段开A3, top 段关A3)
print("\n=== 规则: 无票/同票段用含A3, 唯一最高票段用去A3 ===")
ok = 0
for q in qids:
    s = seg_of(on[q])
    src = off[q] if s == "top" else on[q]
    if src["student_top_letter"] == src["gold_letter"]:
        ok += 1
print(f"acc={ok/n:.4f}  Δ vs 含A3={ok/n - tot_on/n:+.4f}")
