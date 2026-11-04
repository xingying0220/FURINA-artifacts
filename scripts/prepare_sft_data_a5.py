#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""A5 SFT 数据准备：单答案+已采纳+score>0 的题 -> 训练 A5 答案生成器
输入: 问题标题+正文+检索案例(复用 bge_m3_train.faiss)  目标: accepted 答案正文
与 run_zero_flow_v3.py 的 A5_SYSTEM/A5_USER 保持一致(无 A1 依赖, 无僵化结构)
"""
import os, re, json, html, random, argparse
import numpy as np
import pandas as pd

BGE_MODEL = "/root/autodl-tmp/models/bge-m3"
FAISS_PATH = "/root/autodl-tmp/faiss_index/bge_m3_train.faiss"
META_PATH = "/root/autodl-tmp/faiss_index/question_meta.parquet"
PAIRS = "/root/autodl-tmp/multi_splits/multi_train_pairs.parquet"
PARQUETS = [f"/root/autodl-tmp/data/{y}.parquet" for y in (2024, 2025, 2026)]
OUT_DIR = "/root/autodl-tmp/sft_data_a5"
SPLITS_DIR = "/root/autodl-tmp/multi_splits"

SIM_MIN = 0.6
TOPK = 3
CASE_CHARS = 400          # 案例摘录截断(与 zero_flow 的 700 不同, 为塞进 2048 token)
QBODY_CHARS = 1500
ANS_MIN, ANS_MAX = 500, 2500   # 答案正文长度过滤(完整答案, 不截断目标)
N_TRAIN = 19000
N_VAL = 1000
SEED = 42

A5_SYSTEM = (
    'You are a senior Stack Overflow answerer. You write complete, self-contained answers for questions that have '
    'no answer yet. You ground every API call, flag, and parameter in the retrieved solved cases; when the cases do '
    'not cover something, you mark it "unverified" instead of inventing it. You never ask for more information and '
    'never refuse to answer.'
)

A5_USER = """Write the final answer for the question below, as Markdown (no JSON, no meta-commentary about being an AI). This draft goes through a single A2/A3 review and a single A4 gate — there is no revision round and no external escalation, so it must be correct and complete on the first pass.

Requirements:
1. Diagnose the root cause briefly, then give the complete fix.
2. The fix must be complete runnable code in fenced block(s), imports included. Every API, parameter, and version-sensitive detail MUST match how it is used in the retrieved cases; if a detail is not covered by any case, append the comment `# unverified: <why>` on that line.
3. Explain briefly why it works.
4. NEVER invent APIs, flags, parameters, or package names. If the cases don't show it, mark "unverified" — never guess.
5. NEVER fabricate error messages, benchmarks, or "I tested this" claims.
6. A reader with only this answer must be able to apply the fix.

Question title: {title}
Question body: {question_body}
Retrieved solved cases (top-3, training-set index): {top3_cases}"""


def html_to_text(s):
    if not isinstance(s, str):
        return ""
    s = re.sub(r"<[^>]+>", "", s)
    s = html.unescape(s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    s = re.sub(r"[ \t]{2,}", " ", s)
    return s.strip()


def truncate(s, n):
    return s if len(s) <= n else s[:n] + " ...[truncated]"


def format_cases(cases):
    if not cases:
        return "(no case with similarity >= 0.6 — mark version-sensitive details with `# unverified: <why>`)"
    lines = []
    for i, c in enumerate(cases, 1):
        lines.append(f"Retrieved case #{i} (solved, accepted answer, similarity {c['sim']}): "
                     f"{c['title']} --- Accepted answer excerpt: {c['accepted_excerpt']}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default=OUT_DIR)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    rng = random.Random(SEED)

    # ---------- 1. 收集候选池 ----------
    print("[a5prep] loading parquets ...", flush=True)
    qs_list, ans_list = [], []
    for pq in PARQUETS:
        df = pd.read_parquet(pq, columns=["Id", "PostTypeId", "AcceptedAnswerId", "Score",
                                          "Body", "Title", "Tags", "AnswerCount", "ParentId"])
        qs_list.append(df[df.PostTypeId == 1])
        ans_list.append(df[df.PostTypeId == 2])
    qs = pd.concat(qs_list, ignore_index=True)
    ans = pd.concat(ans_list, ignore_index=True)
    print(f"[a5prep] questions={len(qs)} answers={len(ans)}", flush=True)

    # 单答案 + 已采纳
    cand = qs[(qs.AnswerCount == 1) & (qs.AcceptedAnswerId.notna())].copy()
    ans_by_id = ans.set_index("Id")
    cand = cand[cand.AcceptedAnswerId.isin(ans_by_id.index)]
    cand["ans_score"] = cand.AcceptedAnswerId.map(ans_by_id["Score"])
    cand["ans_body_raw"] = cand.AcceptedAnswerId.map(ans_by_id["Body"])
    cand = cand[cand.ans_score > 0]
    cand["ans_body"] = cand.ans_body_raw.map(html_to_text)
    cand["q_body"] = cand.Body.map(html_to_text)
    L = cand.ans_body.str.len()
    cand = cand[(L >= ANS_MIN) & (L <= ANS_MAX)]
    # 排除仲裁 split 题
    split_ids = set()
    for f in ("multi_train_pairs.parquet", "multi_val_pairs.parquet", "multi_test_pairs.parquet"):
        p = os.path.join(SPLITS_DIR, f)
        if os.path.exists(p):
            split_ids.update(pd.read_parquet(p, columns=["QuestionId"]).QuestionId.astype(int))
    cand = cand[~cand.Id.isin(split_ids)]
    print(f"[a5prep] candidate pool after filters: {len(cand)}", flush=True)

    # 采样: score 降序取前 3 万, 再随机抽 2 万 (质量锚 + 随机覆盖)
    cand = cand.sort_values("ans_score", ascending=False).head(30000)
    if len(cand) > N_TRAIN + N_VAL:
        cand = cand.sample(N_TRAIN + N_VAL, random_state=SEED)
    idx = list(cand.index)
    rng.shuffle(idx)
    val_idx = set(idx[:N_VAL])
    print(f"[a5prep] sampled: train={len(idx)-len(val_idx)} val={len(val_idx)}", flush=True)

    # ---------- 2. 检索 (批量编码) ----------
    import faiss
    from sentence_transformers import SentenceTransformer
    print("[a5prep] loading BGE-M3 + FAISS ...", flush=True)
    model = SentenceTransformer(BGE_MODEL, device="cpu")
    index = faiss.read_index(FAISS_PATH)
    meta = pd.read_parquet(META_PATH)
    meta_qids = meta.QuestionId.astype(int).values
    pair_df = pd.read_parquet(PAIRS, columns=["QuestionId", "AnswerId", "AnswerBody",
                                              "AcceptedAnswerId", "Title"])
    pair_g = pair_df.groupby("QuestionId")
    acc_map = {}   # qid -> (title, accepted_body_text)
    for qid, g in pair_g:
        acc = g["AcceptedAnswerId"].iloc[0]
        row = g[g["AnswerId"] == acc]
        if len(row):
            acc_map[int(qid)] = (str(g["Title"].iloc[0]),
                                 html_to_text(row["AnswerBody"].iloc[0]))
    print(f"[a5prep] index pool questions with accepted: {len(acc_map)}", flush=True)

    queries = (cand.Title.fillna("") + " " + cand.Tags.fillna("")).tolist()
    print(f"[a5prep] encoding {len(queries)} queries ...", flush=True)
    embs = model.encode(queries, batch_size=96, normalize_embeddings=True,
                        show_progress_bar=True).astype("float32")
    sims_all, idxs_all = index.search(embs, 12)

    # ---------- 3. 组装样本 ----------
    n_done = 0
    f_train = open(os.path.join(args.out_dir, "A5_train.jsonl"), "w", encoding="utf-8")
    f_val = open(os.path.join(args.out_dir, "A5_val.jsonl"), "w", encoding="utf-8")
    for pos, (qid, row) in enumerate(cand.iterrows()):
        hits, seen = [], set()
        for sim, ix in zip(sims_all[pos].tolist(), idxs_all[pos].tolist()):
            if len(hits) >= TOPK or sim < SIM_MIN:
                break
            pool_qid = int(meta_qids[int(ix)])
            if pool_qid in seen or pool_qid == int(qid):
                continue
            if pool_qid not in acc_map:
                continue
            seen.add(pool_qid)
            title, body = acc_map[pool_qid]
            hits.append({"sim": round(float(sim), 3), "title": title,
                         "accepted_excerpt": truncate(body, CASE_CHARS)})
        user = A5_USER.format(title=truncate(html_to_text(str(row.Title)), 200),
                              question_body=truncate(row.q_body, QBODY_CHARS),
                              top3_cases=format_cases(hits))
        rec = {"QuestionId": int(qid), "system": A5_SYSTEM, "user": user,
               "target": row.ans_body}
        fh = f_val if pos in val_idx else f_train
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        n_done += 1
        if n_done % 2000 == 0:
            print(f"[a5prep] wrote {n_done}", flush=True)
    f_train.close()
    f_val.close()
    print(f"[a5prep] DONE train+val={n_done} -> {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
