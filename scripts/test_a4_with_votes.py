#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""A4 票数先验门槛测试
对比：A4 无票数（基线）vs A4 有票数（实验）
取 200 题 val 子集，只用 A4（复用已有 A1/A2/A3 报告）
"""
import json, os, time, sys, random
import pandas as pd
from openai import OpenAI

ENV_FILE = "/root/autodl-tmp/.env"
MODEL = "deepseek-flash"
BASE_URL = "https://api.deepseek.com"
MAX_TOKENS = 2048
NO_THINK = {"thinking": {"type": "disabled"}}

PAYLOADS = "/root/autodl-tmp/teacher_payloads.jsonl"
TRAJ = "/root/autodl-tmp/teacher_trajectories_t3_retrieval.jsonl"
PARQUETS = ["/root/autodl-tmp/data/2024.parquet",
            "/root/autodl-tmp/data/2025.parquet",
            "/root/autodl-tmp/data/2026.parquet"]

# 旧 A4 prompt（无票数，基线）
SYS_OLD = ("You are the A4 Arbiter of a Stack Overflow answer arbitration pipeline. "
           "Given the question, candidates and the A1/A2/A3 reports, rank candidates by p_best summing to 1.0 "
           "using only the three reports; reason <=12 words each. "
           "disputed=true iff top two p_best differ by <0.15. "
           "HARD RULES: votes, posting time, answer order and answer length are never evidence; "
           "do not invent APIs, versions or behaviors not stated in the input. Be extremely terse; "
           "this is machine-reading data, not prose. Return exactly one compact JSON object, no fences, no extra text. "
           'Schema: {"ranking": [{"candidate": "X", "p_best": 0.0, "reason": ""}], '
           '"disputed": false, "dispute_reason": ""}')

# 新 A4 prompt（有票数先验）
SYS_NEW = ("You are the A4 Arbiter of a Stack Overflow answer arbitration pipeline. "
           "Given the question, candidates, vote counts, and the A1/A2/A3 reports, rank candidates by p_best summing to 1.0. "
           "Use vote counts as a prior; use the three reports to confirm or override the prior when evidence is strong. "
           "reason <=12 words each. disputed=true iff top two p_best differ by <0.15. "
           "HARD RULES: posting time, answer order and answer length are never evidence; "
           "do not invent APIs, versions or behaviors not stated in the input. Be extremely terse; "
           "this is machine-reading data, not prose. Return exactly one compact JSON object, no fences, no extra text. "
           'Schema: {"ranking": [{"candidate": "X", "p_best": 0.0, "reason": ""}], '
           '"disputed": false, "dispute_reason": ""}')


def load_key():
    with open(ENV_FILE) as f:
        for line in f:
            if line.startswith("DEEPSEEK_API_KEY="):
                return line.strip().split("=", 1)[1]
    raise SystemExit("DEEPSEEK_API_KEY missing")


def build_score_map():
    """从 parquet 构建 answer_id -> score 映射"""
    score_map = {}
    for pq in PARQUETS:
        df = pd.read_parquet(pq, columns=["Id", "Score"])
        for _, row in df.iterrows():
            score_map[int(row["Id"])] = int(row["Score"])
    return score_map


def extract_json(text):
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start:i + 1])
                    except Exception:
                        return None
    return None


def chat(client, messages, tries=5):
    delay = 2.0
    for i in range(tries):
        try:
            r = client.chat.completions.create(
                model=MODEL, messages=messages, temperature=0,
                max_tokens=MAX_TOKENS, extra_body=NO_THINK,
            )
            return r.choices[0].message.content, r.usage.prompt_tokens, r.usage.completion_tokens
        except Exception as e:
            if i == tries - 1:
                raise
            time.sleep(delay)
            delay = min(delay * 2, 60)


def compact(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def main():
    N = 200  # 测试题数

    print("loading score map...", flush=True)
    score_map = build_score_map()
    print(f"  score_map: {len(score_map)} entries", flush=True)

    # 加载 payloads
    qid2payload = {}
    with open(PAYLOADS, encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
                qid2payload[int(r["QuestionId"])] = r
            except Exception:
                pass
    print(f"payloads: {len(qid2payload)}", flush=True)

    # 加载所有 ok 轨迹，然后随机抽样 N 题
    all_items = []
    with open(TRAJ, encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except Exception:
                continue
            if r.get("status") != "ok":
                continue
            qid = int(r["QuestionId"])
            payload = qid2payload.get(qid)
            if not payload:
                continue
            t = r.get("trajectory", {})
            if not all(k in t for k in ["profile", "examinations", "critiques", "ranking"]):
                continue
            all_items.append((qid, payload, r, t))
    print(f"all ok items: {len(all_items)}", flush=True)
    random.seed(42)
    items = random.sample(all_items, min(N, len(all_items)))
    print(f"sampled {len(items)} items (seed=42)", flush=True)
    print(f"test items: {len(items)}", flush=True)

    # 同时计算票数基线
    vote_correct = 0
    vote_total = 0
    zero_vote = 0
    for qid, payload, traj, t in items:
        gold = traj.get("gold_letter")
        cand_map = payload.get("cand_map", {})
        best_cand = None
        best_score = -999
        for cand, aid in cand_map.items():
            s = score_map.get(int(aid), 0)
            if s > best_score:
                best_score = s
                best_cand = cand
        if best_score == 0:
            zero_vote += 1
        vote_total += 1
        if best_cand == gold:
            vote_correct += 1
    print(f"vote baseline: {vote_correct}/{vote_total} = {vote_correct/vote_total:.4f} (zero_vote={zero_vote})", flush=True)

    client = OpenAI(api_key=load_key(), base_url=BASE_URL, timeout=120, max_retries=0)

    results = {"old": {"correct": 0, "total": 0, "tokens": {"p": 0, "c": 0}},
               "new": {"correct": 0, "total": 0, "tokens": {"p": 0, "c": 0}}}

    for idx, (qid, payload, traj, t) in enumerate(items):
        user_text = payload["user"]
        gold = traj.get("gold_letter")
        cand_map = payload.get("cand_map", {})

        prof = compact(t["profile"])
        exam = compact(t["examinations"])
        crit = compact({"critiques": t.get("critiques", {})})

        # 基线 A4（无票数）
        a4_user_old = (user_text + "\n\n[A1 Profile Report]\n" + prof +
                       "\n\n[A2 Examination Report]\n" + exam +
                       "\n\n[A3 Critique Report]\n" + crit)

        # 实验 A4（有票数）
        vote_str = ", ".join(f"{c}: {score_map.get(int(aid), 0)}"
                             for c, aid in sorted(cand_map.items()))
        a4_user_new = (user_text + "\n\n[A1 Profile Report]\n" + prof +
                       "\n\n[A2 Examination Report]\n" + exam +
                       "\n\n[A3 Critique Report]\n" + crit +
                       "\n\n[Vote Counts]\n" + vote_str)

        for label, sys_prompt, user_text_a4 in [("old", SYS_OLD, a4_user_old),
                                                  ("new", SYS_NEW, a4_user_new)]:
            try:
                raw, pt, ct = chat(client, [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": user_text_a4},
                ])
                data = extract_json(raw)
                if data and "ranking" in data and data["ranking"]:
                    top1 = data["ranking"][0].get("candidate", "")
                    results[label]["total"] += 1
                    if top1 == gold:
                        results[label]["correct"] += 1
                results[label]["tokens"]["p"] += pt
                results[label]["tokens"]["c"] += ct
            except Exception as e:
                print(f"  Q{qid} {label} error: {e}", flush=True)

        if (idx + 1) % 20 == 0:
            o = results["old"]
            n = results["new"]
            print(f"  [{idx+1}/{len(items)}] old={o['correct']}/{o['total']} "
                  f"new={n['correct']}/{n['total']}", flush=True)

    # 最终结果
    print("\n=== RESULTS ===", flush=True)
    for label in ["old", "new"]:
        r = results[label]
        acc = r["correct"] / r["total"] if r["total"] else 0
        cost_p = r["tokens"]["p"] / 1_000_000
        cost_c = r["tokens"]["c"] / 1_000_000
        print(f"{label}: acc={acc:.4f} ({r['correct']}/{r['total']}) "
              f"tokens={r['tokens']['p']}+{r['tokens']['c']} "
              f"cost~¥{cost_p * 1 + cost_c * 4:.2f}", flush=True)

    delta = (results["new"]["correct"] / max(results["new"]["total"], 1) -
             results["old"]["correct"] / max(results["old"]["total"], 1)) * 100
    print(f"\nDelta: {delta:+.2f}pp", flush=True)
    print("GO" if delta >= 2 else "NO-GO", flush=True)


if __name__ == "__main__":
    main()
