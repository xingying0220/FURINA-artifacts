#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""统计 A3 SFT 教师标签中的 \\' 非法转义与 JSON 合法率"""
import json

for split in ["train", "val"]:
    P = f"/root/autodl-tmp/sft_data_t3_retrieval/A3_{split}.jsonl"
    rows = [json.loads(l) for l in open(P)]
    n_bad_apos = 0
    n_json_bad = 0
    examples = []
    for x in rows:
        t = [m for m in x["messages"] if m["role"] == "assistant"][0]["content"]
        if "\\'" in t:
            n_bad_apos += 1
            if len(examples) < 3:
                i = t.find("\\'")
                examples.append(t[max(0, i-40):i+10])
        try:
            json.loads(t)
        except Exception:
            n_json_bad += 1
    n = len(rows)
    print(f"{split}: n={n}  含\\'的={n_bad_apos} ({n_bad_apos/n:.1%})  json.loads失败={n_json_bad} ({n_json_bad/n:.1%})")
    for e in examples:
        print("   ...", e)
