#!/usr/bin/env python3
"""检查 train/val 数据划分现状与剩余可用数据量"""
import json
import pyarrow.parquet as pq

PARTS = {2024: "/root/autodl-tmp/data/2024.parquet",
         2025: "/root/autodl-tmp/data/2025.parquet",
         2026: "/root/autodl-tmp/data/2026.parquet"}

train_ids, val_ids = set(), set()
with open("/root/autodl-tmp/teacher_payloads.jsonl") as f:
    for line in f:
        train_ids.add(int(json.loads(line)["QuestionId"]))
with open("/root/autodl-tmp/val_payloads.jsonl") as f:
    for line in f:
        val_ids.add(int(json.loads(line)["QuestionId"]))

print(f"train={len(train_ids)}  val={len(val_ids)}  overlap={len(train_ids & val_ids)}")

year_ids = {}
for y, p in PARTS.items():
    t = pq.read_table(p, columns=["Id"])
    year_ids[y] = set(t.column("Id").to_pylist())
    print(f"{y}: {len(year_ids[y])} questions in parquet")

all_used = train_ids | val_ids
for y in [2024, 2025, 2026]:
    used_in_year = len(year_ids[y] & all_used)
    free_in_year = len(year_ids[y] - all_used)
    print(f"{y}: used={used_in_year}  unused={free_in_year}")

all_parquet = set().union(*year_ids.values())
print(f"\ntotal parquet={len(all_parquet)}  used={len(all_used & all_parquet)}  unused={len(all_parquet - all_used)}")

# train/val 的年份构成
for name, ids in [("train", train_ids), ("val", val_ids)]:
    comp = {y: len(ids & year_ids[y]) for y in [2024, 2025, 2026]}
    print(f"{name} year mix: {comp}")
