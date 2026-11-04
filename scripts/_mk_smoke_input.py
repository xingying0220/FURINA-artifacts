#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""构造路由器冒烟输入：6 条混合记录
- 3 条 val_payloads（带候选）-> select 路由
- 2 条 A5_val 解析出 title/body -> generate 路由（build，现检索）
- 1 条 A5_val 预烘焙 user -> generate 路由（baked，直接复用）
用法: python scripts/_mk_smoke_input.py  （服务器路径固定）
"""
import json, re

VAL = "/root/autodl-tmp/val_payloads.jsonl"
A5 = "/root/autodl-tmp/sft_data_a5/A5_val.jsonl"
OUT = "/root/autodl-tmp/router_smoke_input.jsonl"

out = []
n_sel = 0
for line in open(VAL, encoding="utf-8"):
    it = json.loads(line)
    if len(it.get("cand_map") or {}) >= 2 and it.get("user"):
        out.append({"QuestionId": it["QuestionId"], "user": it["user"],
                    "cand_map": it["cand_map"], "gold_letter": it["gold_letter"]})
        n_sel += 1
    if n_sel >= 3:
        break

n_built = n_baked = 0
for line in open(A5, encoding="utf-8"):
    it = json.loads(line)
    if n_built < 2:
        m = re.search(r"Question title: (.*)\nQuestion body: (.*?)\nRetrieved solved cases",
                      it["user"], re.S)
        if not m:
            continue
        out.append({"QuestionId": it["QuestionId"], "title": m.group(1),
                    "body": m.group(2), "tags": "", "target": it.get("target", "")})
        n_built += 1
    elif n_baked < 1:
        out.append({"QuestionId": it["QuestionId"], "user": it["user"],
                    "target": it.get("target", "")})
        n_baked += 1
    else:
        break

with open(OUT, "w", encoding="utf-8") as f:
    for r in out:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"wrote {len(out)} -> {OUT} (select={n_sel} gen_build={n_built} gen_baked={n_baked})")
