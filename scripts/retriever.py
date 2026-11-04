#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""BGE-M3 + FAISS 检索器封装（仲裁主线 + 零回答帖生成分支共用）

职责：检索「训练集中已解决的同类题」作事实锚点，注入 A2/A3/A4（绝不注入 A1）
- 输入：item（含 QuestionId, title, tags, user 等字段）
- 输出：cases 列表 [{"qid","sim","title","accepted_excerpt"}]，可 format_cases() 转文本

依赖：
  BGE_MODEL = /root/autodl-tmp/models/bge-m3
  FAISS_PATH = /root/autodl-tmp/faiss_index/bge_m3_train.faiss
  META_PATH  = /root/autodl-tmp/faiss_index/question_meta.parquet
  PAIRS      = /root/autodl-tmp/multi_splits/multi_train_pairs.parquet

线程安全：单例 model + index + meta，多线程并发 retrieve() 安全（只读）
批量编码：retrieve_batch(items) 一次编码所有 query，避免单条 N 次 API 调用
"""
import os
import re
import html
import json
from typing import List, Dict, Any

os.environ.setdefault("SENTENCE_TRANSFORMERS_HOME", "/root/autodl-tmp/hf_cache")

BGE_MODEL = "/root/autodl-tmp/models/bge-m3"
FAISS_PATH = "/root/autodl-tmp/faiss_index/bge_m3_train.faiss"
META_PATH = "/root/autodl-tmp/faiss_index/question_meta.parquet"
PAIRS = "/root/autodl-tmp/multi_splits/multi_train_pairs.parquet"
SIM_MIN = 0.6
TOPK = 3
CASE_CHARS = 700  # 与 run_zero_flow_v2.py 对齐
SEARCH_K = 12  # FAISS 召回数（去重 + 自身过滤后取 top-3）


def html_to_text(raw: str) -> str:
    """SO HTML -> 纯文本（保留 code/pre 块）"""
    if not isinstance(raw, str):
        return ""
    s = raw
    s = re.sub(r"(?is)<pre[^>]*>(.*?)</pre>",
               lambda m: "\n```\n" + re.sub(r"<[^>]+>", "", m.group(1)) + "\n```\n", s)
    s = re.sub(r"(?is)<code[^>]*>(.*?)</code>",
               lambda m: "`" + re.sub(r"<[^>]+>", "", m.group(1)) + "`", s)
    s = re.sub(r"(?is)<img[^>]*alt=[\"']([^\"']*)[\"'][^>]*>", r"[image: \1]", s)
    s = re.sub(r"(?is)<(li|p|br|h[1-6]|tr|div)[^>]*>", "\n", s)
    s = re.sub(r"<[^>]+>", "", s)
    s = html.unescape(s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    s = re.sub(r"[ \t]{2,}", " ", s)
    return s.strip()


def truncate(s: str, n: int) -> str:
    return s if len(s) <= n else s[:n] + f"\n...[truncated, {len(s)-n} more chars]"


def shrink_candidates(raw: str, max_chars: int) -> str:
    """截断原始 payload 中每个候选答案的正文（问题本体不动）。

    A4 覆盖修复专用：被 2048 max_length 丢弃的样本主要是候选正文过长，
    按候选逐条截断可在不丢题的前提下压入长度。max_chars=0 表示不截断。
    训练数据生成与评测共用本函数，保证两端口径一致。
    """
    if not max_chars:
        return raw
    i = raw.find("Candidates (anonymized")
    if i < 0:
        return raw
    head, block = raw[:i], raw[i:]
    parts = re.split(r"(?=\[Candidate [A-Z]\])", block)
    out = [parts[0]]
    for p in parts[1:]:
        nl = p.find("\n")
        if nl < 0:
            out.append(p)
            continue
        tag, body = p[:nl], p[nl + 1:]
        if len(body) > max_chars:
            body = body[:max_chars] + f"\n...[truncated {len(body)-max_chars} chars]"
        out.append(tag + "\n" + body)
    return head + "".join(out)


class Retriever:
    """单例检索器（懒加载，首次实例化才加载模型 + 索引）"""

    def __init__(self, sim_min: float = SIM_MIN, topk: int = TOPK,
                 case_chars: int = CASE_CHARS):
        import faiss
        import pandas as pd
        from sentence_transformers import SentenceTransformer
        self.sim_min = sim_min
        self.topk = topk
        self.case_chars = case_chars
        self.model = SentenceTransformer(BGE_MODEL, device="cpu")
        self.index = faiss.read_index(FAISS_PATH)
        self.meta = pd.read_parquet(META_PATH)
        self._pairs_df = None  # 懒加载 PAIRS（仅在 fetch_cases 时）

    def _load_pairs(self):
        if self._pairs_df is None:
            import pandas as pd
            self._pairs_df = pd.read_parquet(
                PAIRS,
                columns=["QuestionId", "AnswerId", "AnswerBody", "AcceptedAnswerId", "Title"],
            )
        return self._pairs_df

    def _query_text(self, item: Dict[str, Any]) -> str:
        """构造检索 query：优先 title+tags 字段；fallback 从 user 文本解析

        val_payloads.jsonl / teacher_payloads.jsonl 只有 user 字段（含
        "Title: ...\nTags: <a><b>\nQuestion body:..."），需从 user 解析
        """
        title = item.get("title")
        tags = item.get("tags")
        if title or tags:
            return (str(title or "") + " " + str(tags or "")).strip()
        user_text = item.get("user", "") or ""
        if not user_text:
            return ""
        import re
        m_t = re.search(r"^Title:\s*(.+)$", user_text, re.MULTILINE)
        m_g = re.search(r"^Tags:\s*([^\n]+)$", user_text, re.MULTILINE)
        title = m_t.group(1).strip() if m_t else ""
        tags = m_g.group(1).strip() if m_g else ""
        return (title + " " + tags).strip()

    def retrieve(self, item: Dict[str, Any]) -> List[Dict[str, Any]]:
        """单题检索，返回 cases 列表（同 run_zero_flow_v2.retrieve_cases 口径）"""
        import numpy as np
        q = self._query_text(item)
        if not q:
            return []
        emb = self.model.encode([q], normalize_embeddings=True).astype("float32")
        sims, idxs = self.index.search(emb, SEARCH_K)
        hits, seen = [], set()
        self_qid = int(item.get("QuestionId", -1))
        for sim, idx in zip(sims[0].tolist(), idxs[0].tolist()):
            if len(hits) >= self.topk:
                break
            if sim < self.sim_min:
                break
            qid = int(self.meta.iloc[int(idx)]["QuestionId"])
            if qid in seen or qid == self_qid:
                continue
            seen.add(qid)
            hits.append((qid, float(sim)))
        return self._fetch_cases(hits)

    def retrieve_batch(self, items: List[Dict[str, Any]]) -> List[List[Dict[str, Any]]]:
        """批量检索（一次编码所有 query，比逐条 retrieve 快 N 倍）

        评测 1858 题时必用，单题模式会卡在 BGE-M3 CPU 编码 1858 次
        """
        import numpy as np
        queries = [self._query_text(it) for it in items]
        # 空 query 用空字符串占位（检索时会 sim 极低，自然过滤）
        valid_idx = [i for i, q in enumerate(queries) if q]
        if not valid_idx:
            return [[] for _ in items]
        valid_qs = [queries[i] for i in valid_idx]
        embs = self.model.encode(valid_qs, normalize_embeddings=True,
                                batch_size=32).astype("float32")
        # 逐条 search（FAISS 单次 search 支持批量，但内存峰值高，分批）
        results_by_valid = []
        for emb in embs:
            sims, idxs = self.index.search(emb.reshape(1, -1), SEARCH_K)
            hits, seen = [], set()
            qid_self = int(items[valid_idx[len(results_by_valid)]].get("QuestionId", -1))
            for sim, idx in zip(sims[0].tolist(), idxs[0].tolist()):
                if len(hits) >= self.topk:
                    break
                if sim < self.sim_min:
                    break
                qid = int(self.meta.iloc[int(idx)]["QuestionId"])
                if qid in seen or qid == qid_self:
                    continue
                seen.add(qid)
                hits.append((qid, float(sim)))
            results_by_valid.append(self._fetch_cases(hits))
        # 回填到原 items 顺序
        out = [[] for _ in items]
        for vi, cases in zip(valid_idx, results_by_valid):
            out[vi] = cases
        return out

    def _fetch_cases(self, hits):
        """从 train pairs parquet 取 accepted answer 摘要"""
        if not hits:
            return []
        df = self._load_pairs()
        cases = []
        for qid, sim in hits:
            g = df[df["QuestionId"] == qid]
            if not len(g):
                continue
            acc = int(g["AcceptedAnswerId"].iloc[0])
            row = g[g["AnswerId"] == acc]
            body = html_to_text(row["AnswerBody"].iloc[0]) if len(row) else ""
            title = str(g["Title"].iloc[0])
            cases.append({
                "qid": qid,
                "sim": round(sim, 3),
                "title": title,
                "accepted_excerpt": truncate(body, self.case_chars),
            })
        return cases


def format_cases(cases: List[Dict[str, Any]], topk: int = 0,
                 case_chars: int = 0) -> str:
    """cases -> 注入 A2/A3/A4 的文本块（与 run_zero_flow_v2.format_cases 一致）

    topk=0 表示全部保留；case_chars=0 表示 excerpt 不二次截断。
    A4 覆盖修复时可传 topk=2, case_chars=400 压缩检索块。
    """
    if not cases:
        return ("(no case with similarity >= 0.6 — "
                "mark version-sensitive details with `# unverified: <why>`)")
    use = cases if not topk else cases[:topk]
    lines = []
    for i, c in enumerate(use, 1):
        excerpt = c["accepted_excerpt"]
        if case_chars and len(excerpt) > case_chars:
            excerpt = excerpt[:case_chars] + f" ...[truncated {len(excerpt)-case_chars} chars]"
        lines.append(
            f"Retrieved case #{i} (solved, accepted answer, similarity {c['sim']}): "
            f"{c['title']} --- Accepted answer excerpt: {excerpt}"
        )
    return "\n".join(lines)


# 注入标签（与 eval_student_pipeline.py 现有 [A1 Profile Report] 风格对齐）
CASES_BLOCK_TAG = "[Retrieved Solved Cases]"


def build_injection_text(cases: List[Dict[str, Any]], topk: int = 0,
                         case_chars: int = 0) -> str:
    """构造注入到 user prompt 的检索块（带标签）"""
    return f"\n\n{CASES_BLOCK_TAG}\n" + format_cases(cases, topk, case_chars)


if __name__ == "__main__":
    # 自检：跑一题验证
    import sys
    if len(sys.argv) < 4:
        print("Usage: retriever.py <qid> <title> <tags>")
        sys.exit(1)
    item = {"QuestionId": int(sys.argv[1]), "title": sys.argv[2], "tags": sys.argv[3]}
    r = Retriever()
    cases = r.retrieve(item)
    print(json.dumps(cases, ensure_ascii=False, indent=2))
    print("\n--- injection text ---")
    print(build_injection_text(cases))
