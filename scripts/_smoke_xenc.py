#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""train_xenc_baseline 解析逻辑冒烟：3 个 split 各取样验证解析成功率。"""
import sys
sys.path.insert(0, "/root/autodl-tmp/scripts")
from train_xenc_baseline import load_pairs

for name, path in (("train", "/root/autodl-tmp/teacher_payloads.jsonl"),
                   ("val", "/root/autodl-tmp/val_payloads.jsonl"),
                   ("test", "/root/autodl-tmp/test_payloads.jsonl")):
    pairs, skipped = load_pairs(path, is_train=(name == "train"))
    print(f"{name}: items={len(pairs)} skipped={skipped}")
    if name == "train":
        pos = sum(y for _, _, y in pairs)
        print(f"  pos={pos} rate={pos/len(pairs):.3f}")
        q, a, y = pairs[0]
        print(f"  sample q[:80]={q[:80]!r}")
        print(f"  sample a[:80]={a[:80]!r} y={y}")
    else:
        s = pairs[0]
        print(f"  qid={s['qid']} gold={s['gold']} cands={[l for l,_ in s['cands']]}")
