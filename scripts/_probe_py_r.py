# -*- coding: utf-8 -*-
"""从 payload 抽 tool_cache 中 python defects 块原文，找疑似 R 误标的。"""
import json, re, sys

BASE = "/root/autodl-tmp"
cache = sys.argv[1] if len(sys.argv) > 1 else f"{BASE}/tool_cache_val.jsonl"
FENCE = re.compile(r"```[^\n]*\n(.*?)```", re.S)
MRK = re.compile(r"^\[Candidate ([A-Z])\]\s*$", re.M)

R_MARK = re.compile(
    r"\bletters\[|\b(?:c|seq|length|which|sum|mean|data\.frame)\s*[^=]*<-"
    r"|(?m)^\s*[a-z]\.\d+\s*=|\b[a-z]\.\d+\s*<-|%\s*[<>]?%\s*"
    r"|\bNA\b|\bNULL\b|->\s")

tools = {}
for line in open(cache, encoding="utf-8"):
    r = json.loads(line)
    tools[int(r["QuestionId"])] = r

hits = 0
total = 0
for line in open(f"{BASE}/val_payloads.jsonl", encoding="utf-8"):
    p = json.loads(line)
    qid = int(p["QuestionId"])
    t = tools.get(qid)
    if not t:
        continue
    marks = [(m.start(), m.end(), m.group(1)) for m in MRK.finditer(p["user"])]
    for letter, c in t["candidates"].items():
        for bi, b in enumerate(c["blocks"], 1):
            if b["lang"] != "python" or b["status"] != "defects":
                continue
            if not any(f["tool"] == "python-ast" for f in b["findings"]):
                continue
            total += 1
            txt = ""
            for i, (s, e, L) in enumerate(marks):
                if L == letter:
                    end = marks[i + 1][0] if i + 1 < len(marks) else len(p["user"])
                    txt = p["user"][e:end]
            blocks = FENCE.findall(txt)
            code = blocks[bi - 1] if bi - 1 < len(blocks) else ""
            marks_r = R_MARK.findall(code)
            if len(marks_r) >= 2:
                hits += 1
                print(f"Q{qid} cand {letter} block#{bi} Rmarks={marks_r[:4]}")
                for ln in code.splitlines()[:8]:
                    print("   |", ln[:100])
                print()
print(f"python-ast defects={total}, suspicious R-like={hits}")
