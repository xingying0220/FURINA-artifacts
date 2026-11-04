# -*- coding: utf-8 -*-
"""1) 位置启发式: 只看候选的'最后一个可判块'(通常是最终方案)是否有缺陷
   2) 按 finding 工具类型区分 gold 率
   3) 随机抽 40 个 tree-sitter 缺陷候选, 导出证据供人工审计"""
import json, random, sys
from collections import Counter

BASE = "/root/autodl-tmp"
payloads = {int(json.loads(l)["QuestionId"]): json.loads(l)
            for l in open(f"{BASE}/val_payloads.jsonl", encoding="utf-8")}
tools = {}
for line in open(f"{BASE}/tool_cache_val.jsonl", encoding="utf-8"):
    r = json.loads(line)
    tools[int(r["QuestionId"])] = r


def pos_verdict(c, mode):
    checked = [b for b in c["blocks"] if b["status"] in ("defects", "checked_clean")]
    if not checked:
        return None
    b = checked[-1] if mode == "last" else checked[0]
    return b["status"]


for mode in ("last", "first", "all_clean"):
    sup = opp = 0
    rate_g = rate_ng = 0
    n_g = n_ng = 0
    for qid, p in payloads.items():
        t = tools.get(qid)
        if not t:
            continue
        gold = p["gold_letter"]
        cs = t["candidates"]
        if gold not in cs:
            continue
        gv = pos_verdict(cs[gold], mode) if mode != "all_clean" else (
            "checked_clean" if all(b["status"] != "defects"
                                   for b in cs[gold]["blocks"]
                                   if b["status"] in ("defects", "checked_clean"))
            and any(b["status"] == "checked_clean" for b in cs[gold]["blocks"]) else
            ("defects" if any(b["status"] == "defects" for b in cs[gold]["blocks"]) else None))
        if gv:
            n_g += 1
            rate_g += gv == "defects"
        for letter, c in cs.items():
            if letter == gold:
                continue
            nv = pos_verdict(c, mode) if mode != "all_clean" else (
                "checked_clean" if all(b["status"] != "defects"
                                       for b in c["blocks"]
                                       if b["status"] in ("defects", "checked_clean"))
                and any(b["status"] == "checked_clean" for b in c["blocks"]) else
                ("defects" if any(b["status"] == "defects" for b in c["blocks"]) else None))
            if nv:
                n_ng += 1
                rate_ng += nv == "defects"
            if gv == "checked_clean" and nv == "defects":
                sup += 1
            if gv == "defects" and nv == "checked_clean":
                opp += 1
    print(f"[{mode:9s}] gold缺陷率={rate_g/max(n_g,1):.3f}(n={n_g}) "
          f"非gold缺陷率={rate_ng/max(n_ng,1):.3f}(n={n_ng}) 支持gold={sup} 反对gold={opp}")

# ---- 按工具类型
print("\n=== finding 工具 × gold (块级) ===")
tab = Counter()
for qid, p in payloads.items():
    t = tools.get(qid)
    gold = p["gold_letter"]
    for letter, c in t["candidates"].items():
        for b in c["blocks"]:
            for f in b.get("findings", []):
                tab[(f["tool"], letter == gold)] += 1
for k in sorted(tab):
    print(f"  {k[0]:18s} {'gold' if k[1] else 'nongold'}={tab[k]}")

# ---- 随机抽样导出 tree-sitter 缺陷
random.seed(7)
pool = []
for qid, p in payloads.items():
    t = tools[qid]
    for letter, c in t["candidates"].items():
        for bi, b in enumerate(c["blocks"], 1):
            if b["status"] == "defects" and any(
                    f["tool"] == "tree-sitter" for f in b["findings"]):
                pool.append((qid, letter, bi, b["lang"], p["gold_letter"]))
sample = random.sample(pool, min(40, len(pool)))
with open(f"{BASE}/tool_ts_audit_sample.jsonl", "w", encoding="utf-8") as f:
    for row in sample:
        f.write(json.dumps(dict(zip(
            ("QuestionId", "cand", "block", "lang", "gold"), row)), ensure_ascii=False) + "\n")
print(f"\n抽样 {len(sample)} 条 tree-sitter 缺陷 -> tool_ts_audit_sample.jsonl")

# 导出这 40 个块的证据行（不读代码原文无法判真伪, 从 payload 重取）
import re
FENCE = re.compile(r"```[^\n]*\n(.*?)```", re.S)
MRK = re.compile(r"^\[Candidate ([A-Z])\]\s*$", re.M)
out = open(f"{BASE}/tool_ts_audit_evidence.txt", "w", encoding="utf-8")
for qid, letter, bi, lang, gold in sample:
    user = payloads[qid]["user"]
    marks = [(m.start(), m.end(), m.group(1)) for m in MRK.finditer(user)]
    txt = ""
    for i, (s, e, L) in enumerate(marks):
        if L == letter:
            end = marks[i + 1][0] if i + 1 < len(marks) else len(user)
            txt = user[e:end]
    blocks = FENCE.findall(txt)
    code = blocks[bi - 1] if bi - 1 < len(blocks) else ""
    blk = tools[qid]["candidates"][letter]["blocks"][bi - 1]
    out.write(f"\n===== Q{qid} cand {letter} (gold={gold}) block#{bi} lang={lang}\n")
    for f in blk["findings"]:
        out.write(f"  FLAG L{f['line']}: {f['message']} | {f['evidence']}\n")
    lines = code.splitlines()
    for ln in blk["findings"]:
        lo = max(0, ln["line"] - 3)
        hi = min(len(lines), ln["line"] + 2)
        for j in range(lo, hi):
            out.write(f"  {j+1:3d}| {lines[j][:110]}\n")
        out.write("  ...\n")
out.close()
print("证据 -> tool_ts_audit_evidence.txt")
