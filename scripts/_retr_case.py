#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""为 q79266971 现算检索案例（Retriever 走 CPU，不干扰 GPU 训练）"""
import sys, json
sys.path.insert(0, "/root/autodl-tmp/scripts")

from retriever import Retriever

QID = 79266971
VAL_PAYLOADS = "/root/autodl-tmp/val_payloads.jsonl"

item = None
with open(VAL_PAYLOADS, encoding="utf-8") as f:
    for line in f:
        rec = json.loads(line)
        if int(rec.get("QuestionId", -1)) == QID:
            item = rec
            break

assert item is not None, "qid not found in val_payloads"
print("payload keys:", sorted(item.keys()), flush=True)

r = Retriever()  # BGE-M3 device="cpu"
cases = r.retrieve(item)
print(json.dumps(cases, ensure_ascii=False, indent=2))
