#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Baseline 2: LLM 零样本单调用（无多 agent、无检索、无票数）

在官方 multi_test split (1860 题) 上评测，与 Baseline 1 / A4 / 票数基线同测试集。
单次调用：题目 + 候选答案 -> 直接选最佳答案字母。
"""
import json
import re
import time
import pandas as pd
from openai import OpenAI

BASE = r"d:\SO\stackoverflow_agree_disagree_2years"
PARQUETS = [f"{BASE}\\2024.parquet", f"{BASE}\\2025.parquet", f"{BASE}\\2026.parquet"]
ENV_FILE = r"C:\Users\Y9000P\.trae-cn\.env"  # 本地若无 key 则改这里
MODEL = "deepseek-chat"
BASE_URL = "https://api.deepseek.com"

SYS = ("You are given a Stack Overflow question and multiple candidate answers. "
       "Select the single best answer that solves the question. "
       "Reply with ONLY the letter (A, B, C, ...) of the best answer, nothing else.")


def load_key():
    import os
    for p in [ENV_FILE, r"C:\Users\Y9000P\.env"]:
        if os.path.exists(p):
            with open(p) as f:
                for line in f:
                    if line.startswith("DEEPSEEK_API_KEY="):
                        return line.strip().split("=", 1)[1]
    return os.environ.get("DEEPSEEK_API_KEY", "")


def clean_body(s, limit=2500):
    s = re.sub(r"<[^>]+>", " ", str(s))
    s = re.sub(r"\s+", " ", s).strip()
    return s[:limit]


def main():
    print("loading test split...", flush=True)
    te = pd.read_parquet(f"{BASE}\\multi_splits\\multi_test_pairs.parquet")

    print("loading question bodies...", flush=True)
    qid2qbody, qid2title = {}, {}
    for pq in PARQUETS:
        df = pd.read_parquet(pq, columns=["Id", "PostTypeId", "Body", "Title"])
        qs = df[df["PostTypeId"] == 1]
        for _, r in qs.iterrows():
            qid2qbody[int(r["Id"])] = str(r["Body"])
            qid2title[int(r["Id"])] = str(r["Title"])
        del df

    # 组题：QuestionId -> [(AnswerId, body)] 按答案位置排序
    te = te.sort_values(["QuestionId", "answer_position"])
    questions = {}
    for qid, g in te.groupby("QuestionId"):
        questions[int(qid)] = {
            "title": qid2title.get(int(qid), ""),
            "qbody": qid2qbody.get(int(qid), ""),
            "answers": [(int(r["AnswerId"]), str(r["AnswerBody"]),
                         int(r["AcceptedAnswerId"])) for _, r in g.iterrows()],
        }
    print(f"test questions: {len(questions)}", flush=True)

    key = load_key()
    if not key:
        raise SystemExit("No API key found")
    client = OpenAI(api_key=key, base_url=BASE_URL, timeout=120, max_retries=2)

    results = []
    correct = total = 0
    t0 = time.time()
    for i, (qid, q) in enumerate(sorted(questions.items())):
        letters = [chr(65 + j) for j in range(len(q["answers"]))]
        cand_text = "\n\n".join(
            f"[Candidate {L}]\n{clean_body(b)}" for L, (aid, b, _) in zip(letters, q["answers"]))
        user = (f"Question: {q['title']}\n\n{clean_body(q['qbody'], 3000)}\n\n"
                f"{cand_text}\n\nWhich candidate is the best answer? Reply with only the letter.")
        gold_aid = q["answers"][0][2]  # 同题所有行 AcceptedAnswerId 相同
        try:
            r = client.chat.completions.create(
                model=MODEL,
                messages=[{"role": "system", "content": SYS},
                          {"role": "user", "content": user}],
                temperature=0, max_tokens=8)
            txt = (r.choices[0].message.content or "").strip()
            m = re.search(r"\b([A-Z])\b", txt.upper())
            pred_L = m.group(1) if m else ""
            if pred_L in letters:
                pred_aid = q["answers"][letters.index(pred_L)][0]
                ok = int(pred_aid == gold_aid)
            else:
                pred_aid, ok = None, 0
            pt, ct = r.usage.prompt_tokens, r.usage.completion_tokens
        except Exception as e:
            print(f"  Q{qid} error: {e}", flush=True)
            pred_L, pred_aid, ok, pt, ct = "", None, 0, 0, 0
        total += 1
        correct += ok
        results.append({"QuestionId": qid, "pred_letter": pred_L, "pred_answer_id": pred_aid,
                        "gold_answer_id": gold_aid, "correct": ok, "pt": pt, "ct": ct})
        if (i + 1) % 100 == 0:
            el = time.time() - t0
            print(f"  [{i+1}/{len(questions)}] acc={correct/total:.4f} "
                  f"({el/60:.1f}min, ~¥{(sum(r['pt'] for r in results)/1e6)*1.5:.1f})", flush=True)

    with open(f"{BASE}\\baseline2_zeroshot_results.jsonl", "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 分场景
    df = pd.DataFrame(results)
    scores = te.groupby("QuestionId")["AnswerScore"].agg(["max", lambda g: (g == g.max()).sum()])
    scores.columns = ["max_score", "n_max"]
    df = df.merge(scores, left_on="QuestionId", right_index=True)
    df["scene"] = df.apply(lambda r: "zero" if r["max_score"] == 0
                           else ("tied" if r["n_max"] > 1 else "unique"), axis=1)
    print(f"\n=== Baseline2 LLM zero-shot: acc = {correct/total:.4f} ({correct}/{total}) ===", flush=True)
    for s, g in df.groupby("scene"):
        print(f"  {s}: {g['correct'].mean():.4f} ({g['correct'].sum()}/{len(g)})", flush=True)
    cost = (df["pt"].sum() / 1e6) * 1 + (df["ct"].sum() / 1e6) * 4
    print(f"cost: ~¥{cost:.2f} (idle price)", flush=True)


if __name__ == "__main__":
    main()
