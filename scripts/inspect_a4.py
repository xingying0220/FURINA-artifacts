#!/usr/bin/env python
"""检查 A4 训练配置来源：max_steps / global_step / 数据量 / batch 配置。"""
import json, glob, os

TS = "/root/autodl-tmp/adapters/A4_seed42/checkpoint-3000/trainer_state.json"
d = json.load(open(TS))
print("=== trainer_state.json (checkpoint-3000) ===")
print("global_step:", d.get("global_step"))
print("max_steps:", d.get("max_steps"))
print("epoch:", d.get("epoch"))
print("num_train_epochs:", d.get("num_train_epochs"))
lh = d.get("log_history", [])
print("log entries:", len(lh))
if lh:
    last = lh[-1]
    print("last log:", {k: last[k] for k in ("step", "loss", "grad_norm", "learning_rate", "epoch") if k in last})

# A4 训练数据量
print("\n=== A4 SFT data ===")
for f in sorted(glob.glob("/root/autodl-tmp/sft_data/A4*.jsonl")):
    with open(f) as fh:
        n = sum(1 for _ in fh)
    print(f"  {os.path.basename(f)}: {n} examples")

# train_qlora.py 的 batch / accum 配置
print("\n=== train_qlora.py config lines ===")
tp = "/root/autodl-tmp/scripts/train_qlora.py"
if os.path.exists(tp):
    with open(tp) as fh:
        for line in fh:
            if any(k in line for k in ("batch_size", "grad_accum", "num_train", "max_step", "per_device", "world_size", "TrainingArguments", "epochs")):
                print("  " + line.rstrip())
