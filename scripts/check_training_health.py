#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""检查训练健康状态：loss/梯度/NaN/OOM + 输入长度 vs max_seq_len"""
import re, glob

print("=== train_qlora.py 配置 ===")
with open("/root/autodl-tmp/scripts/train_qlora.py") as f:
    for line in f:
        if any(k in line for k in ["max_seq_length", "batch_size", "per_device", "gradient_accum", "truncation"]):
            print(f"  {line.strip()}")

print("\n=== T3 A2 training log health ===")
logs = sorted(glob.glob("/root/autodl-tmp/logs/train_A2_t3ret.log"))
if not logs:
    print("no t3ret log")
else:
    with open(logs[0], errors="ignore") as f:
        txt = f.read()
    # loss 行
    loss_lines = re.findall(r"loss.*=\s*([0-9.eE+-]+)", txt)
    if loss_lines:
        losses = [float(x) for x in loss_lines[-20:]]
        print(f"  latest 20 losses: min={min(losses):.4f} max={max(losses):.4f} last={losses[-1]:.4f}")
        print(f"  trend: {'stable' if abs(losses[-1]-losses[-5])<0.5 else 'DRIFTING'}")
    # OOM/NaN/Error
    for kw in ["OutOfMemoryError", "RuntimeError", "NaN", "Overflow", "nan loss"]:
        c = txt.count(kw)
        if c:
            print(f"  WARNING: {kw} count={c}")
    # 最近 loss
    last = re.findall(r"loss.*=\s*([0-9.eE+-]+)", txt.split("\r")[-1])
    if last:
        print(f"  last loss: {last[-1]}")

print("\n=== GPU memory trend ===")
import subprocess
r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader"],
                   capture_output=True, text=True)
print(f"  current: {r.stdout.strip()}")

print("\n=== SFT max seq len check ===")
# 检查有多少样本超过 4096（默认截断长度）
import json
path = "/root/autodl-tmp/sft_data_t3_retrieval/A2_train.jsonl"
cnt, over, max_len = 0, 0, 0
with open(path, encoding="utf-8") as f:
    for line in f:
        r = json.loads(line)
        msgs = r.get("messages", [])
        total = sum(len(m.get("content", "")) for m in msgs)
        max_len = max(max_len, total)
        if total > 4096:
            over += 1
        cnt += 1
print(f"  samples={cnt}, over_4096={over} ({over/cnt*100:.1f}%), max_len={max_len}")
