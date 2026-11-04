#!/usr/bin/env python
"""retriever 自检：取 val_payloads 第一题，加载 BGE-M3+FAISS，打印检索结果"""
import json, time, sys
sys.path.insert(0, "/root/autodl-tmp/scripts")
from retriever import Retriever, build_injection_text

t0 = time.time()
with open("/root/autodl-tmp/val_payloads.jsonl", encoding="utf-8") as f:
    item = json.loads(f.readline())
print(f"item: qid={item['QuestionId']} title={item.get('title','')[:60]} tags={item.get('tags','')[:40]}")

r = Retriever()
print(f"Retriever loaded in {time.time()-t0:.1f}s")

t1 = time.time()
cases = r.retrieve(item)
print(f"retrieve() in {time.time()-t1:.1f}s -> {len(cases)} cases")
for c in cases:
    print(f"  sim={c['sim']} qid={c['qid']} title={c['title'][:50]}")
    print(f"    excerpt: {c['accepted_excerpt'][:200]}")

print("\n--- injection text (first 500 chars) ---")
print(build_injection_text(cases)[:500])
print(f"\nTotal time: {time.time()-t0:.1f}s")
