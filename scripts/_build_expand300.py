#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""扩样 300 题构建（纯 CPU）：候选池新建题 + BGE-M3/FAISS 检索烘焙 A5 user
池子口径与 prepare_sft_data_a5.py 完全一致：
  单答案 + 已采纳 + score>0 + 答案正文 500-2500 字符 + 排除仲裁 split
排除：A5_train 全部 + 已评测 90 题（a5gen/records.jsonl）
注意：A5_train/val 的 "QuestionId" 实为 prepare_sft_data_a5.py 拼接帧的行位置
（L152 iterrows 解包 qid=index 标签所致），不是 SO 题 Id；故排除按行位置做，
本脚本 cand 的 index 恰为同一拼接帧的原始行位置（同 parquet 同过滤即同位置）。
输出 jsonl 的 QuestionId 为真实 SO Id（便于审计）。
分层：has_code 用原始 Body 的 <pre>/<code> 判定（精确），目标 180 代码 + 120 非代码，交叉补齐
检索：bge_m3_train.faiss + question_meta.parquet + multi_train_pairs.parquet（同源），
      SIM_MIN=0.6 TOPK=3 CASE_CHARS=400 QBODY_CHARS=1500 title 200 —— 与训练格式逐字一致
输出：a5gen/expand300_input.jsonl（schema 与 A5_val 相同，直接喂 eval_a5_generation.py）
      a5gen/expand300_report.json
"""
import os, re, json, html, random, argparse

BASE = "/root/autodl-tmp"
BGE_MODEL = f"{BASE}/models/bge-m3"
FAISS_PATH = f"{BASE}/faiss_index/bge_m3_train.faiss"
META_PATH = f"{BASE}/faiss_index/question_meta.parquet"
PAIRS = f"{BASE}/multi_splits/multi_train_pairs.parquet"
PARQUETS = [f"{BASE}/data/{y}.parquet" for y in (2024, 2025, 2026)]
SPLITS_DIR = f"{BASE}/multi_splits"
TRAIN = f"{BASE}/sft_data_a5/A5_train.jsonl"
USED = f"{BASE}/a5gen/records.jsonl"
OUT_JSONL = f"{BASE}/a5gen/expand300_input.jsonl"
OUT_REPORT = f"{BASE}/a5gen/expand300_report.json"

SIM_MIN, TOPK, CASE_CHARS, QBODY_CHARS, TITLE_CHARS = 0.6, 3, 400, 1500, 200
N_CODE, N_NONCODE, SEED = 180, 120, 42
CODE_RE = re.compile(r"<pre[ >]|<code[ >]", re.I)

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
        return ("(no case with similarity >= 0.6 — mark version-sensitive details "
                "with `# unverified: <why>`)")
    lines = []
    for i, c in enumerate(cases, 1):
        lines.append(
            f"Retrieved case #{i} (solved, accepted answer, similarity {c['sim']}): "
            f"{c['title']} --- Accepted answer excerpt: {c['accepted_excerpt']}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_code", type=int, default=N_CODE)
    ap.add_argument("--n_noncode", type=int, default=N_NONCODE)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    # ---- 1. 候选池（与 prepare_sft_data_a5.py 同口径） ----
    import pandas as pd
    print("[exp300] loading parquets ...", flush=True)
    qs_list, ans_list = [], []
    for pq in PARQUETS:
        df = pd.read_parquet(pq, columns=["Id", "PostTypeId", "AcceptedAnswerId", "Score",
                                          "Body", "Title", "Tags", "AnswerCount"])
        qs_list.append(df[df.PostTypeId == 1])
        ans_list.append(df[df.PostTypeId == 2])
    qs = pd.concat(qs_list, ignore_index=True)
    ans = pd.concat(ans_list, ignore_index=True)
    cand = qs[(qs.AnswerCount == 1) & (qs.AcceptedAnswerId.notna())].copy()
    ans_by_id = ans.set_index("Id")
    cand = cand[cand.AcceptedAnswerId.isin(ans_by_id.index)]
    cand["ans_score"] = cand.AcceptedAnswerId.map(ans_by_id["Score"])
    cand["ans_body_raw"] = cand.AcceptedAnswerId.map(ans_by_id["Body"])
    cand = cand[cand.ans_score > 0]
    cand["ans_body"] = cand.ans_body_raw.map(html_to_text)
    L = cand.ans_body.str.len()
    cand = cand[(L >= 500) & (L <= 2500)]
    split_ids = set()
    for f in ("multi_train_pairs.parquet", "multi_val_pairs.parquet",
              "multi_test_pairs.parquet"):
        p = os.path.join(SPLITS_DIR, f)
        if os.path.exists(p):
            split_ids.update(pd.read_parquet(p, columns=["QuestionId"])
                             .QuestionId.astype(int))
    cand = cand[~cand.Id.isin(split_ids)]
    # 质量锚：score 降序前 3 万（与 prepare 的池一致）
    cand = cand.sort_values("ans_score", ascending=False).head(30000)
    print(f"[exp300] quality pool: {len(cand)}", flush=True)

    # ---- 2. 排除 train + 已评测 90（按行位置，见 docstring） ----
    train_ids = {int(json.loads(l)["QuestionId"]) for l in open(TRAIN, encoding="utf-8")}
    used_ids = set()
    if os.path.exists(USED):
        used_ids = {int(json.loads(l)["QuestionId"]) for l in open(USED, encoding="utf-8")}
    exclude_pos = train_ids | used_ids
    hit = cand.index.isin(exclude_pos)
    print(f"[exp300] pool positions hit by train+used: {int(hit.sum())}", flush=True)
    cand = cand[~hit]
    print(f"[exp300] after exclude train({len(train_ids)})+used({len(used_ids)}): "
          f"{len(cand)}", flush=True)

    # ---- 3. has_code 分层抽样 ----
    has_code = {int(q): bool(CODE_RE.search(b or ""))
                for q, b in zip(cand.Id.astype(int), cand.Body)}
    code_pool = sorted(q for q in cand.Id.astype(int) if has_code[q])
    non_pool = sorted(q for q in cand.Id.astype(int) if not has_code[q])
    print(f"[exp300] pool: code={len(code_pool)} noncode={len(non_pool)}", flush=True)
    pick_c = rng.sample(code_pool, min(args.n_code, len(code_pool)))
    pick_n = rng.sample(non_pool, min(args.n_noncode, len(non_pool)))
    sc, sn = set(pick_c), set(pick_n)
    if len(pick_c) < args.n_code:
        rest = [q for q in non_pool if q not in sn]
        pick_c += rng.sample(rest, min(args.n_code - len(pick_c), len(rest)))
        sc = set(pick_c)
    if len(pick_n) < args.n_noncode:
        rest = [q for q in code_pool if q not in sc]
        pick_n += rng.sample(rest, min(args.n_noncode - len(pick_n), len(rest)))
    chosen = sorted(pick_c + pick_n)
    print(f"[exp300] chosen: code={len(pick_c)} noncode={len(pick_n)} "
          f"total={len(chosen)}", flush=True)
    # 泄漏守卫：chosen 对应的行位置必须与 exclude_pos 不相交
    leak = set(int(i) for i in cand[cand.Id.isin(set(chosen))].index) & exclude_pos
    if leak:
        raise SystemExit(f"[exp300] FATAL leak: {len(leak)} chosen in train/used positions")

    # ---- 4. 检索烘焙（BGE-M3 cpu + FAISS，同 prepare） ----
    import faiss
    from sentence_transformers import SentenceTransformer
    print("[exp300] loading BGE-M3 + FAISS ...", flush=True)
    model = SentenceTransformer(BGE_MODEL, device="cpu")
    index = faiss.read_index(FAISS_PATH)
    meta = pd.read_parquet(META_PATH)
    meta_qids = meta.QuestionId.astype(int).values
    pair_df = pd.read_parquet(PAIRS, columns=["QuestionId", "AnswerId", "AnswerBody",
                                              "AcceptedAnswerId", "Title"])
    pair_g = pair_df.groupby("QuestionId")
    acc_map = {}
    for qid, g in pair_g:
        acc = g["AcceptedAnswerId"].iloc[0]
        row = g[g["AnswerId"] == acc]
        if len(row):
            acc_map[int(qid)] = (str(g["Title"].iloc[0]),
                                 html_to_text(row["AnswerBody"].iloc[0]))
    print(f"[exp300] retrieval pool with accepted: {len(acc_map)}", flush=True)

    sub = cand[cand.Id.isin(set(chosen))].copy()
    sub = sub.set_index(sub.Id.astype(int)).loc[chosen]
    queries = (sub.Title.fillna("") + " " + sub.Tags.fillna("")).tolist()
    print(f"[exp300] encoding {len(queries)} queries ...", flush=True)
    embs = model.encode(queries, batch_size=64, normalize_embeddings=True,
                        show_progress_bar=False).astype("float32")
    sims_all, idxs_all = index.search(embs, 12)

    n_case0 = 0
    with open(OUT_JSONL, "w", encoding="utf-8") as f:
        for pos, (qid, row) in enumerate(sub.iterrows()):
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
            if not hits:
                n_case0 += 1
            user = A5_USER.format(
                title=truncate(html_to_text(str(row.Title)), TITLE_CHARS),
                question_body=truncate(html_to_text(str(row.Body)), QBODY_CHARS),
                top3_cases=format_cases(hits))
            rec = {"QuestionId": int(qid), "system": A5_SYSTEM, "user": user,
                   "target": row.ans_body}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    tl = [len(html_to_text(str(r))) for r in sub.ans_body]
    rep = {
        "n": len(chosen), "code": len(pick_c), "noncode": len(pick_n),
        "zero_case_items": n_case0,
        "pool_code": len(code_pool), "pool_noncode": len(non_pool),
        "excluded_train": len(train_ids), "excluded_used90": len(used_ids),
        "excluded_positions_hit": int(hit.sum()),
        "target_chars_mean": round(sum(tl) / len(tl), 1),
        "seed": args.seed, "qids": chosen,
    }
    with open(OUT_REPORT, "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1)
    print(f"[exp300] wrote {len(chosen)} -> {OUT_JSONL} (zero_case={n_case0})", flush=True)
    print(f"[exp300] DONE n={rep['n']} code={rep['code']} noncode={rep['noncode']}",
          flush=True)


if __name__ == "__main__":
    main()
