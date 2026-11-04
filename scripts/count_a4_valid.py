#!/usr/bin/env python
"""复现 train_qlora.py 的数据加载链，精确定位样本丢弃发生在哪一步。"""
import json

PATH = "/root/autodl-tmp/sft_data/A4_train.jsonl"

# 1. 原始行数
raw_lines = 0
with open(PATH, encoding="utf-8") as f:
    for _ in f:
        raw_lines += 1
print(f"1. raw lines (wc):          {raw_lines}")

# 2. load_jsonl：跳过 json.loads 失败的行（与 train_qlora.py L16-24 一致）
valid = []
bad_lines = []
with open(PATH, encoding="utf-8") as f:
    for i, line in enumerate(f):
        try:
            valid.append(json.loads(line))
        except Exception as e:
            bad_lines.append((i, str(e)[:60], line[:80]))
print(f"2. valid JSON (load_jsonl): {len(valid)}")
print(f"   malformed skipped:       {len(bad_lines)}")

# 3. to_prompt_completion 前置检查：messages 结构完整？
struct_bad = 0
for ex in valid:
    msgs = ex.get("messages")
    if not isinstance(msgs, list) or len(msgs) < 1:
        struct_bad += 1
print(f"3. structurally OK (msgs):  {len(valid) - struct_bad}")
print(f"   struct-bad (no msgs):    {struct_bad}")

# 4. 推算 Trainer max_steps（per_device=1, grad_accum=4, world_size=1, epochs=1）
import math
N = len(valid) - struct_bad  # 实际进 map 的行数
max_steps = math.ceil(N / 4)
print(f"\n4. effective N -> Trainer:  {N}")
print(f"   ceil(N/4) x 1 epoch =    {max_steps}")
print(f"   trainer_state says:      3489")
print(f"   match: {max_steps == 3489}")

# 5. 看几条坏行长什么样
print(f"\n5. first 5 malformed lines (idx, err, head):")
for idx, err, head in bad_lines[:5]:
    print(f"   line{idx}: {err} | {head!r}")
