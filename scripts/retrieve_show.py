#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""One-off: run BGE-M3+FAISS retrieval for one question, print JSON cases.
Usage: retrieve_show.py <qid> <title> <tags>"""
import os, sys, json
os.environ.setdefault("SENTENCE_TRANSFORMERS_HOME", "/root/autodl-tmp/hf_cache")

QID, TITLE, TAGS = sys.argv[1], sys.argv[2], sys.argv[3]
BGE_MODEL = "/root/autodl-tmp/models/bge-m3"
FAISS_PATH = "/root/autodl-tmp/faiss_index/bge_m3_train.faiss"
META_PATH = "/root/autodl-tmp/faiss_index/question_meta.parquet"
PAIRS = "/root/autodl-tmp/multi_splits/multi_train_pairs.parquet"
SIM_MIN, TOPK, CASE_CHARS = 0.6, 3, 700


def html_to_text(raw):
    import re, html
    if not isinstance(raw, str):
        return ""
    s = raw
    s = re.sub(r"(?is)<pre[^>]*>(.*?)</pre>", lambda m: "\n```\n" + re.sub(r"<[^>]+>", "", m.group(1)) + "\n```\n", s)
    s = re.sub(r"(?is)<code[^>]*>(.*?)</code>", lambda m: "`" + re.sub(r"<[^>]+>", "", m.group(1)) + "`", s)
    s = re.sub(r"(?is)<img[^>]*alt=[\"']([^\"']*)[\"'][^>]*>", r"[image: \1]", s)
    s = re.sub(r"(?is)<(li|p|br|h[1-6]|tr|div)[^>]*>", "\n", s)
    s = re.sub(r"<[^>]+>", "", s)
    s = html.unescape(s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def truncate(s, n):
    return s if len(s) <= n else s[:n] + f"...[{len(s)-n} more chars]"


import faiss, pandas as pd
from sentence_transformers import SentenceTransformer

model = SentenceTransformer(BGE_MODEL, device="cpu")
index = faiss.read_index(FAISS_PATH)
meta = pd.read_parquet(META_PATH)
q = TITLE + " " + TAGS
emb = model.encode([q], normalize_embeddings=True).astype("float32")
sims, idxs = index.search(emb, 12)
hits, seen = [], set()
for sim, idx in zip(sims[0].tolist(), idxs[0].tolist()):
    if len(hits) >= TOPK:
        break
    if sim < SIM_MIN:
        break
    qid = int(meta.iloc[int(idx)]["QuestionId"])
    if qid in seen or qid == int(QID):
        continue
    seen.add(qid)
    hits.append((qid, float(sim)))

df = pd.read_parquet(PAIRS, columns=["QuestionId", "AnswerId", "AnswerBody", "AcceptedAnswerId", "Title"])
cases = []
for qid, sim in hits:
    g = df[df["QuestionId"] == qid]
    if not len(g):
        continue
    acc = int(g["AcceptedAnswerId"].iloc[0])
    row = g[g["AnswerId"] == acc]
    cases.append({"qid": qid, "sim": round(sim, 3),
                  "title": str(g["Title"].iloc[0]),
                  "excerpt": truncate(html_to_text(row["AnswerBody"].iloc[0]) if len(row) else "", 300)})
print(json.dumps(cases, ensure_ascii=False, indent=1))
