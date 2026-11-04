#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""诊断 A3 QC 失败：检查 A3 SFT 标签格式/长度 vs QC 期望 schema"""
import json

BASE = "/root/autodl-tmp/sft_data_t3_retrieval/A3_{}.jsonl"
for split in ["train", "val"]:
    rows = [json.loads(l) for l in open(BASE.format(split))]
    print(f"=== {split}: {len(rows)} 条 ===")
    r = rows[0]
    print("消息角色序列:", [m["role"] for m in r["messages"]])
    target = [m for m in r["messages"] if m["role"] == "assistant"][0]["content"]
    print("TARGET 样例（前 1200 字符）:")
    print(target[:1200])
    # 解析目标
    try:
        d = json.loads(target)
        print("TARGET 顶层键:", list(d.keys()))
        if "critiques" in d:
            k0 = next(iter(d["critiques"]))
            print(f"critiques[{k0}] 内容:", json.dumps(d["critiques"][k0], ensure_ascii=False)[:600])
    except Exception as e:
        print("TARGET 不是合法 JSON:", e)
    # 长度分布（粗估 token ≈ chars/3.2 中英混合保守 chars/2.5）
    L = sorted(len(m2["content"]) for x in rows
               for m2 in x["messages"] if m2["role"] == "assistant")
    import statistics
    print(f"assistant 字符长度: min={L[0]} med={statistics.median(L):.0f} p90={L[int(len(L)*0.9)]} max={L[-1]}")
    over1024 = sum(1 for x in L if x/2.8 > 1024)
    print(f"粗估 token>1024 的条数: {over1024}")
    break
