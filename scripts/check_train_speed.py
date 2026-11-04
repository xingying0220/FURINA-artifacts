#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""对比历次 A2 训练速度 + 输入长度"""
import re, glob, json

print("=== A2 training logs speed ===")
for f in sorted(glob.glob("/root/autodl-tmp/logs/train_A2_*.log")):
    try:
        with open(f, errors="ignore") as fh:
            txt = fh.read()
        its = re.findall(r"(\d+\.?\d*)s/it", txt)
        total = re.findall(r"(\d+)/(\d+) \[", txt.replace("\r", "\n"))
        if its:
            sp = [float(x) for x in its[:50]]
            mx = max(m[1] for m in total) if total else "?"
            print(f"{f.split('/')[-1]}: {sum(sp)/len(sp):.2f}s/it (first50), total_steps={mx}")
    except Exception as e:
        print(f, "ERR", e)

# token 长度对比：T1 sft vs T3 retrieval sft 的 A2 样本
print("\n=== A2 SFT sample input lengths ===")
for tag, path in [("t1", "/root/autodl-tmp/sft_data/A2_train.jsonl"),
                  ("t3_retrieval", "/root/autodl-tmp/sft_data_t3_retrieval/A2_train.jsonl")]:
    try:
        lens = []
        with open(path, encoding="utf-8") as f:
            for i, line in enumerate(f):
                if i >= 300:
                    break
                r = json.loads(line)
                msgs = r.get("messages", [])
                u = " ".join(m.get("content", "") for m in msgs if m.get("role") == "user")
                lens.append(len(u))
        if lens:
            lens.sort()
            print(f"{tag}: n_sample={len(lens)} median_chars={lens[len(lens)//2]} "
                  f"p90={lens[int(len(lens)*0.9)]} max={lens[-1]}")
    except FileNotFoundError:
        print(f"{tag}: {path} NOT FOUND")
