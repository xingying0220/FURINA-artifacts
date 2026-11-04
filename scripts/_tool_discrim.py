# -*- coding: utf-8 -*-
"""工具信号区分度分析:
1) gold vs 非 gold 候选的 static_defect / checked_clean 率(仅在被工具实际覆盖的候选上)
2) 与 stage_cache_full/combo_A2.jsonl 的 fail 标签交叉
"""
import json, sys
from collections import Counter

BASE = "/root/autodl-tmp"
TOOL = sys.argv[1] if len(sys.argv) > 1 else f"{BASE}/tool_cache_val.jsonl"

payloads = {}
for line in open(f"{BASE}/val_payloads.jsonl", encoding="utf-8"):
    r = json.loads(line)
    payloads[int(r["QuestionId"])] = r

tools = {}
for line in open(TOOL, encoding="utf-8"):
    r = json.loads(line)
    tools[int(r["QuestionId"])] = r

# A2 缓存(fail 标签)
a2 = {}
try:
    for line in open(f"{BASE}/stage_cache_full/combo_A2.jsonl", encoding="utf-8"):
        r = json.loads(line)
        ex = (r.get("parsed") or {}).get("examinations") or {}
        a2[int(r["QuestionId"])] = ex
except FileNotFoundError:
    print("A2 cache missing, skip cross-tab")


def verdict(c):
    return c["verdict"]


# ---- 1) gold 区分度（按候选计）
cells = Counter()
tool_by_lang = Counter()
for qid, p in payloads.items():
    t = tools.get(qid)
    if t is None:
        continue
    gold = p.get("gold_letter")
    for letter, c in t["candidates"].items():
        if c["n_blocks"] == 0:
            continue
        is_gold = letter == gold
        v = c["verdict"]
        cells[(v, is_gold)] += 1
        for b in c["blocks"]:
            if b["status"] in ("defects", "checked_clean"):
                tool_by_lang[(b["lang"], b["status"], is_gold)] += 1

print("=== 候选级 verdict × gold (含代码块候选) ===")
for v in ("static_defect", "checked_clean", "unverifiable", "no_code"):
    g, ng = cells[(v, True)], cells[(v, False)]
    tot = g + ng
    if tot:
        print(f"{v:15s} gold={g:4d} 非gold={ng:4d}  gold率={g/tot:.3f}")

print("\n=== 被实际检查的块 × 语言 × gold ===")
for (lg, st, isg), n in sorted(tool_by_lang.items(), key=lambda x: -x[1]):
    print(f"{lg:12s} {st:13s} {'gold' if isg else 'nongold'}={n}")

# 块级区分度: 同一题 gold 与非 gold 同时被检查的配对
pair_def = pair_clean = pair_tot = 0
for qid, p in payloads.items():
    t = tools.get(qid)
    if t is None:
        continue
    gold = p.get("gold_letter")
    cs = t["candidates"]
    if gold not in cs or len(cs) < 2:
        continue
    gv = cs[gold]["verdict"]
    for letter, c in cs.items():
        if letter == gold:
            continue
        nv = c["verdict"]
        if gv == "checked_clean" and nv == "static_defect":
            pair_def += 1          # 工具指向 gold(有利)
        if gv == "static_defect" and nv == "checked_clean":
            pair_clean += 1        # 工具反向(有害)
        pair_tot += 1
print(f"\n同题配对(总 {pair_tot}): 工具支持gold={pair_def} 工具反对gold={pair_clean}")

# ---- 2) 与 A2 fail 交叉
if a2:
    cross = Counter()
    for qid, ex in a2.items():
        t = tools.get(qid)
        if t is None:
            continue
        p = payloads.get(qid, {})
        gold = p.get("gold_letter")
        for letter, e in ex.items():
            if not isinstance(e, dict):
                continue
            cv = (t["candidates"].get(letter) or {}).get("verdict", "?")
            cross[(e.get("code_verifiable"), cv, letter == gold)] += 1
    print("\n=== A2判定 × 工具verdict × gold ===")
    for k in sorted(cross):
        print(f"  A2={k[0]:12s} tool={k[1]:15s} {'gold' if k[2] else 'nongold'}: {cross[k]}")
