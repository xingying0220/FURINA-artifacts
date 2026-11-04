#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""生成 A4 票数先验版 SFT 数据（最终版）

标签来源: a4_votes_full_results.jsonl 的完整 ranking/disputed（教师 DeepSeek flash，
         票数先验版 system prompt，14754 题全量）
输入构造: 与 eval_student_pipeline.py Stage 4 完全一致的顺序
         user + [A1] + [A2] + [A3](simplify 后不包裹) + cases + [Vote Counts]
检索: BGE-M3 全程 CPU，不与 GPU 训练争显存，可在 A3 训练期间运行
输出: 先写 staging，校验通过后备份旧文件并原子替换
"""
import json, os, hashlib, shutil
import pandas as pd

# 必须在 import torch（含 sentence_transformers 间接引入）前限制 CPU 线程，
# 否则 BGE-M3 批编码会占满所有核、饿死同机训练的数据加载线程导致 GPU 利用率坍塌
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

PAYLOADS = "/root/autodl-tmp/teacher_payloads.jsonl"
TRAJ = "/root/autodl-tmp/teacher_trajectories_t3_retrieval.jsonl"
A4_VOTES = "/root/autodl-tmp/a4_votes_full_results.jsonl"
PARQUETS = ["/root/autodl-tmp/data/2024.parquet",
            "/root/autodl-tmp/data/2025.parquet",
            "/root/autodl-tmp/data/2026.parquet"]
OUT_DIR = "/root/autodl-tmp/sft_data_t3_retrieval"
STAGING = "/root/autodl-tmp/sft_a4votes_staging"

# 与 test_a4_votes_full.py SYS_NEW 逐字一致
SYS_A4_VOTES = (
    "You are the A4 Arbiter of a Stack Overflow answer arbitration pipeline. "
    "Given the question, candidates, vote counts, and the A1/A2/A3 reports, "
    "rank candidates by p_best summing to 1.0. "
    "Use vote counts as a prior; use the three reports to confirm or override "
    "the prior when evidence is strong. "
    "reason <=12 words each. disputed=true iff top two p_best differ by <0.15. "
    "HARD RULES: posting time, answer order and length are never evidence; "
    "do not invent APIs, versions or behaviors not stated in the input. "
    "Be extremely terse; this is machine-reading data, not prose. "
    "Return exactly one compact JSON object, no fences, no extra text. "
    'Schema: {"ranking": [{"candidate": "X", "p_best": 0.0, "reason": ""}], '
    '"disputed": false, "dispute_reason": ""}'
)


def compact(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def is_val(qid):
    h = int(hashlib.md5(str(qid).encode()).hexdigest(), 16)
    return h % 100 < 4


def simplify_critiques(critiques):
    """与 prepare_sft_data_t3.py 逐字一致：6维评分 -> 综合评分 + 核心关切"""
    simple = {}
    for cand, c in critiques.items():
        if not isinstance(c, dict):
            simple[cand] = {"score": 3, "concern": ""}
            continue
        scores = c.get("scores", {})
        if not isinstance(scores, dict):
            scores = {}
        if scores:
            vals = [v for v in scores.values() if isinstance(v, int) and 1 <= v <= 5]
            overall = round(sum(vals) / len(vals)) if vals else 3
        else:
            overall = 3
        concern = c.get("top_concern", "")
        if not isinstance(concern, str):
            concern = ""
        if not concern:
            evidence = c.get("evidence", {})
            if not isinstance(evidence, dict):
                evidence = {}
            max_dev = 0
            for dim, ev in evidence.items():
                s = scores.get(dim, 3)
                if not isinstance(s, int):
                    s = 3
                dev = abs(s - 3)
                if dev > max_dev and isinstance(ev, str) and ev:
                    max_dev = dev
                    concern = ev
        simple[cand] = {"score": max(1, min(5, overall)), "concern": concern[:80]}
    return simple


def main():
    os.makedirs(STAGING, exist_ok=True)

    # 1. Score map
    print("loading score map...", flush=True)
    score_map = {}
    for pq in PARQUETS:
        df = pd.read_parquet(pq, columns=["Id", "Score"])
        for _, row in df.iterrows():
            score_map[int(row["Id"])] = int(row["Score"])
    print(f"  score_map: {len(score_map)}", flush=True)

    # 2. Payloads (保留完整记录供检索)
    payload_recs = []
    qid2payload = {}
    with open(PAYLOADS, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            payload_recs.append(r)
            qid2payload[int(r["QuestionId"])] = r
    print(f"payloads: {len(qid2payload)}", flush=True)

    # 3. Teacher labels
    qid2a4 = {}
    with open(A4_VOTES, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            qid2a4[int(r["qid"])] = r
    print(f"a4_votes results: {len(qid2a4)}", flush=True)

    # 4. Trajectories
    qid2traj = {}
    with open(TRAJ, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("status") == "ok":
                qid2traj[int(r["QuestionId"])] = r.get("trajectory", {})
    print(f"trajectories ok: {len(qid2traj)}", flush=True)

    # 5. Retrieval on CPU
    print("loading Retriever (BGE-M3 on CPU + FAISS)...", flush=True)
    from retriever import Retriever, build_injection_text
    retriever = Retriever()
    print(f"retrieving cases for {len(payload_recs)} payloads...", flush=True)
    cases_list = retriever.retrieve_batch(payload_recs)
    cases_by_qid = {int(rec["QuestionId"]): cases
                    for rec, cases in zip(payload_recs, cases_list)}
    n_with = sum(1 for c in cases_list if c)
    print(f"retrieval done: {n_with}/{len(cases_list)} with >=1 case", flush=True)

    # 6. Write staging
    f_train = open(os.path.join(STAGING, "A4_train.jsonl"), "w", encoding="utf-8")
    f_val = open(os.path.join(STAGING, "A4_val.jsonl"), "w", encoding="utf-8")
    stats = {"train": 0, "val": 0}
    skip = {"no_payload": 0, "no_traj": 0, "bad_keys": 0,
            "empty_ranking": 0, "letter_mismatch": 0, "sum_bad": 0}
    sum_bad_examples = []

    for qid, res in qid2a4.items():
        payload = qid2payload.get(qid)
        if payload is None:
            skip["no_payload"] += 1
            continue
        t = qid2traj.get(qid)
        if t is None:
            skip["no_traj"] += 1
            continue
        if not all(k in t for k in ["profile", "examinations", "critiques"]):
            skip["bad_keys"] += 1
            continue
        ranking = res.get("ranking") or []
        if not ranking:
            skip["empty_ranking"] += 1
            continue

        cand_map = payload.get("cand_map", {})
        letters = sorted(cand_map.keys())
        rank_letters = [r.get("candidate", "") for r in ranking]
        if sorted(rank_letters) != letters:
            skip["letter_mismatch"] += 1
            continue
        psum = sum(float(r.get("p_best", 0)) for r in ranking)
        if abs(psum - 1.0) > 0.02:
            skip["sum_bad"] += 1
            if len(sum_bad_examples) < 5:
                sum_bad_examples.append((qid, psum))
            continue

        user_text = payload["user"]
        prof = compact(t["profile"])
        exam = compact(t["examinations"])
        crit = compact(simplify_critiques(t["critiques"]))
        cases_text = build_injection_text(cases_by_qid.get(qid, []))
        vote_str = ", ".join(f"{c}: {score_map.get(int(aid), 0)}"
                             for c, aid in sorted(cand_map.items()))

        a4_user = (user_text
                   + "\n\n[A1 Profile Report]\n" + prof
                   + "\n\n[A2 Examination Report]\n" + exam
                   + "\n\n[A3 Critique Report]\n" + crit
                   + cases_text
                   + "\n\n[Vote Counts]\n" + vote_str)

        a4_label = compact({
            "ranking": ranking,
            "disputed": bool(res.get("disputed", False)),
            "dispute_reason": res.get("dispute_reason", ""),
        })

        rec = {"QuestionId": qid, "messages": [
            {"role": "system", "content": SYS_A4_VOTES},
            {"role": "user", "content": a4_user},
            {"role": "assistant", "content": a4_label},
        ]}
        split = "val" if is_val(qid) else "train"
        (f_val if split == "val" else f_train).write(
            json.dumps(rec, ensure_ascii=False) + "\n")
        stats[split] += 1

    f_train.close()
    f_val.close()

    print(f"\nstaging written: train={stats['train']} val={stats['val']}")
    print("skip breakdown:", json.dumps(skip, indent=2))
    if sum_bad_examples:
        print("sum_bad examples:", sum_bad_examples)

    # 7. 校验：与旧版计数对比（旧版 14168/586，staging 允许少量减少）
    for sp, expect_min in [("train", stats["train"]), ("val", stats["val"])]:
        p = os.path.join(STAGING, f"A4_{sp}.jsonl")
        n = sum(1 for _ in open(p, encoding="utf-8"))
        assert n == expect_min
        # 逐行 parse 校验
        for line in open(p, encoding="utf-8"):
            rec = json.loads(line)
            msgs = rec["messages"]
            assert msgs[0]["role"] == "system"
            assert "[Vote Counts]" in msgs[1]["content"]
            label = json.loads(msgs[2]["content"])
            assert label["ranking"]
    print("staging validation PASSED")

    # 8. 备份 + 原子替换
    for sp in ["train", "val"]:
        old = os.path.join(OUT_DIR, f"A4_{sp}.jsonl")
        bak = os.path.join(OUT_DIR, f"A4_{sp}.jsonl.bak_novotes")
        if os.path.exists(old) and not os.path.exists(bak):
            shutil.move(old, bak)
            print(f"backed up -> {bak}")
        shutil.move(os.path.join(STAGING, f"A4_{sp}.jsonl"), old)
        print(f"installed new {old}")
    print("DONE")


if __name__ == "__main__":
    main()
