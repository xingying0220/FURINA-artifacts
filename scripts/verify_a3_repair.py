#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""验证：1) \\' 是否真非法 2) 补 } 修复率 3) schema 合规"""
import json

# 1. 单测 \\'
t1 = '{"a": "x\\\'y"}'
print("测试串:", repr(t1))
try:
    json.loads(t1)
    print("  json 接受 \\'  (!)")
except json.JSONDecodeError as e:
    print("  \\' 非法:", e.msg, "pos", e.pos)

rows = [json.loads(l) for l in open("diag_a3_raw.jsonl", encoding="utf-8")]

ok_strict = ok_addbrace = ok_full = 0
schema_ok = 0
for r in rows:
    t = r["text"]; s = t.find("{"); frag = t[s:]
    try:
        json.loads(frag); ok_strict += 1
    except Exception:
        pass
    # 修复 A：仅补一个 }
    try:
        d = json.loads(frag + "}"); ok_addbrace += 1
    except Exception:
        d = None
    # 修复 B：先还原 \\' 再补 }
    if d is None:
        try:
            d = json.loads(frag.replace("\\'", "'") + "}")
        except Exception:
            d = None
    if d is not None:
        ok_full += 1
        if "critiques" in d:
            schema_ok += 1

n = len(rows)
print(f"\nn={n}")
print(f"严格解析:        {ok_strict/n:.4f}")
print(f"仅补 }} 后:      {ok_addbrace/n:.4f}")
print(f"补}}+还原\\'后:   {ok_full/n:.4f}（其中含 critiques schema: {schema_ok}）")
