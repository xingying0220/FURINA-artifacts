#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""找 user prompt 中 question/candidates 分界（只读诊断）。"""
import json, glob, os, re

B = "/root/autodl-tmp"
r = json.loads(open(os.path.join(B, "val_payloads.jsonl"), encoding="utf-8").readline())
u = r["user"]
print("LEN:", len(u))
# 打印中段：寻找候选答案分界标记
mid = len(u) // 2
print("--- chars 300..700 (after header) ---")
print(u[300:700])
print("--- search delimiters ---")
for pat in (r"(?im)^\s*(answer|candidate|option)\s*([A-D])\b", r"(?im)^\s*##+\s", r"(?im)^\s*\*\*answer", r"(?im)^\s*-{3,}", r"(?im)^\s*\[answer"):
    ms = re.findall(pat, u)
    print(f"  {pat}: {ms[:6]}")

print("\n-- scripts mentioning prompt build --")
for f in glob.glob(os.path.join(B, "scripts", "*.py")):
    try:
        src = open(f, encoding="utf-8", errors="ignore").read()
    except Exception:
        continue
    if "Question body:" in src or "Candidate" in src:
        for i, line in enumerate(src.splitlines()):
            if "Question body:" in line or "Candidate" in line or "candidate" in line.lower() and "f\"" in line:
                print(f"  {os.path.basename(f)}:{i+1}: {line.strip()[:130]}")
        print("  ---")
