#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""诊断 val payload schema + 定位训练集 payload 文件（只读）。"""
import json, glob, os

B = "/root/autodl-tmp"
r = json.loads(open(os.path.join(B, "val_payloads.jsonl"), encoding="utf-8").readline())
print("KEYS:", list(r.keys()))
for k, v in r.items():
    s = str(v)
    print(f"  {k}: {s[:100]!r}" + (" ..." if len(s) > 100 else ""))

print("\n-- candidates/gold related --")
for k in r:
    kl = k.lower()
    if any(t in kl for t in ("gold", "answer", "cand", "letter")):
        print(f"  {k} = {str(r[k])[:200]!r}")

print("\n-- training payload candidates --")
for pat in ("*.jsonl", "data/*.jsonl", "data/train/*"):
    for f in sorted(glob.glob(os.path.join(B, pat))):
        try:
            n = sum(1 for _ in open(f, encoding="utf-8", errors="ignore"))
        except Exception:
            n = -1
        print(f"  {f}  lines={n}  size={os.path.getsize(f)}")
print("\n-- prepare_sft_data input refs --")
for f in glob.glob(os.path.join(B, "scripts", "prepare_sft_data*.py")):
    for line in open(f, encoding="utf-8", errors="ignore"):
        if "payload" in line.lower() or "train" in line.lower() and ".jsonl" in line:
            print(f"  {os.path.basename(f)}: {line.strip()[:140]}")
