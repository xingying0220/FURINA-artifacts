#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""A4 票数先验全量测试
只跑有票数版 A4（无票数版已有轨迹数据 0.6385）
并发 10 线程，断点续跑
"""
import json, os, time, sys, random
import pandas as pd
from openai import OpenAI
from concurrent.futures import ThreadPoolExecutor, as_completed

ENV_FILE = "/root/autodl-tmp/.env"
MODEL = "deepseek-flash"
BASE_URL = "https://api.deepseek.com"
MAX_TOKENS = 2048
NO_THINK = {"thinking": {"type": "disabled"}}
WORKERS = 10

PAYLOADS = "/root/autodl-tmp/teacher_payloads.jsonl"
TRAJ = "/root/autodl-tmp/teacher_trajectories_t3_retrieval.jsonl"
PARQUETS = ["/root/autodl-tmp/data/2024.parquet",
            "/root/autodl-tmp/data/2025.parquet",
            "/root/autodl-tmp/data/2026.parquet"]
OUT = "/root/autodl-tmp/a4_votes_full_results.jsonl"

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


def compact(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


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


def process_one(args):
    idx, qid, payload, traj, t, score_map, client = args
    user_text = payload["user"]
    gold = traj.get("gold_letter")
    cand_map = payload.get("cand_map", {})

    prof = compact(t["profile"])
    exam = compact(t["examinations"])
    crit = compact({"critiques": t.get("critiques", {})})

    vote_str = ", ".join(f"{c}: {score_map.get(int(aid), 0)}"
                         for c, aid in sorted(cand_map.items()))
    a4_user = (user_text + "\n\n[A1 Profile Report]\n" + prof +
               "\n\n[A2 Examination Report]\n" + exam +
               "\n\n[A3 Critique Report]\n" + crit +
               "\n\n[Vote Counts]\n" + vote_str)

    try:
        raw, pt, ct = chat(client, [
            {"role": "system", "content": SYS_NEW},
            {"role": "user", "content": a4_user},
        ])
        data = extract_json(raw)
        top1 = ""
        if data and "ranking" in data and data["ranking"]:
            top1 = data["ranking"][0].get("candidate", "")
        correct = (top1 == gold) if top1 else False

        # vote baseline
        best_cand = None
        best_score = -999
        for c, aid in cand_map.items():
            s = score_map.get(int(aid), 0)
            if s > best_score:
                best_score = s
                best_cand = c
        vote_correct = (best_cand == gold)
        zero_vote = (best_score == 0)

        return {
            "qid": qid, "gold": gold, "top1": top1, "correct": correct,
            "vote_top1": best_cand, "vote_correct": vote_correct,
            "zero_vote": zero_vote, "pt": pt, "ct": ct,
            "ranking": data.get("ranking", []) if data else [],
            "disputed": data.get("disputed", False) if data else False,
            "dispute_reason": data.get("dispute_reason", "") if data else "",
        }
    except Exception as e:
        return {"qid": qid, "gold": gold, "top1": "", "correct": False,
                "vote_top1": "", "vote_correct": False, "zero_vote": False,
                "pt": 0, "ct": 0, "error": str(e),
                "ranking": [], "disputed": False, "dispute_reason": ""}


def main():
    print("loading score map...", flush=True)
    score_map = build_score_map()
    print(f"  score_map: {len(score_map)} entries", flush=True)

    qid2payload = {}
    with open(PAYLOADS, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            qid2payload[int(r["QuestionId"])] = r
    print(f"payloads: {len(qid2payload)}", flush=True)

    # 断点续跑
    done_qids = set()
    if os.path.exists(OUT):
        with open(OUT, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                    done_qids.add(int(r["qid"]))
                except Exception:
                    pass
        print(f"resume: {len(done_qids)} already done", flush=True)

    all_items = []
    with open(TRAJ, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("status") != "ok":
                continue
            qid = int(r["QuestionId"])
            if qid in done_qids:
                continue
            payload = qid2payload.get(qid)
            if not payload:
                continue
            t = r.get("trajectory", {})
            if not all(k in t for k in ["profile", "examinations", "critiques", "ranking"]):
                continue
            all_items.append((qid, payload, r, t))
    print(f"todo: {len(all_items)}", flush=True)

    client = OpenAI(api_key=load_key(), base_url=BASE_URL, timeout=120, max_retries=0)
    out_f = open(OUT, "a", encoding="utf-8")

    tasks = [(i, qid, payload, r, t, score_map, client)
             for i, (qid, payload, r, t) in enumerate(all_items)]

    correct = 0
    total = 0
    vote_correct = 0
    zero_vote_count = 0
    zero_correct = 0
    nonzero_correct = 0
    nonzero_total = 0
    total_pt = 0
    total_ct = 0
    t_start = time.time()

    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = {pool.submit(process_one, task): task for task in tasks}
        for future in as_completed(futures):
            result = future.result()
            out_f.write(json.dumps(result, ensure_ascii=False) + "\n")
            out_f.flush()

            total += 1
            if result.get("correct"):
                correct += 1
            if result.get("vote_correct"):
                vote_correct += 1
            if result.get("zero_vote"):
                zero_vote_count += 1
                if result.get("correct"):
                    zero_correct += 1
            else:
                nonzero_total += 1
                if result.get("correct"):
                    nonzero_correct += 1
            total_pt += result.get("pt", 0)
            total_ct += result.get("ct", 0)

            if total % 200 == 0:
                acc = correct / total
                vacc = vote_correct / total
                elapsed = time.time() - t_start
                rate = total / elapsed
                eta = (len(all_items) - total) / rate if rate > 0 else 0
                print(f"  [{total}/{len(all_items)}] a4_votes={acc:.4f} vote={vacc:.4f} "
                      f"delta={((acc-vacc)*100):+.2f}pp "
                      f"rate={rate:.1f}/s eta={eta/60:.0f}min "
                      f"cost~¥{total_pt/1e6*1+total_ct/1e6*4:.1f}", flush=True)

    out_f.close()

    # 最终结果
    print("\n=== FINAL RESULTS ===", flush=True)
    acc = correct / total if total else 0
    vacc = vote_correct / total if total else 0
    print(f"A4 with votes: {correct}/{total} = {acc:.4f}", flush=True)
    print(f"Vote baseline: {vote_correct}/{total} = {vacc:.4f}", flush=True)
    print(f"Delta: {(acc-vacc)*100:+.2f}pp", flush=True)
    print(f"Zero-vote: {zero_vote_count}/{total} ({zero_vote_count/max(total,1)*100:.1f}%)", flush=True)
    print(f"  A4 on zero-vote: {zero_correct}/{zero_vote_count} = {zero_correct/max(zero_vote_count,1):.4f}", flush=True)
    print(f"  A4 on non-zero: {nonzero_correct}/{nonzero_total} = {nonzero_correct/max(nonzero_total,1):.4f}", flush=True)
    print(f"Cost: ~¥{total_pt/1e6*1+total_ct/1e6*4:.2f}", flush=True)


if __name__ == "__main__":
    main()
