#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Disputed 全量 pro 重判：2577 题用 deepseek-v4-pro 重跑 A4
- 10 线程并发
- 断点续跑：读已有结果跳过已完成 qid
- 输出 /root/autodl-tmp/a4_pro_disputed_results.jsonl
"""
import json, time, threading
import pandas as pd
from openai import OpenAI

ENV_FILE = "/root/autodl-tmp/.env"
BASE_URL = "https://api.deepseek.com"
PRO_MODEL = "deepseek-v4-pro"
MAX_TOKENS = 2048
NO_THINK = {"thinking": {"type": "disabled"}}
THREADS = 10

PAYLOADS = "/root/autodl-tmp/teacher_payloads.jsonl"
TRAJ = "/root/autodl-tmp/teacher_trajectories_t3_retrieval.jsonl"
A4_FULL = "/root/autodl-tmp/a4_votes_full_results.jsonl"
OUT = "/root/autodl-tmp/a4_pro_disputed_results.jsonl"
PARQUETS = ["/root/autodl-tmp/data/2024.parquet",
            "/root/autodl-tmp/data/2025.parquet",
            "/root/autodl-tmp/data/2026.parquet"]

SYS = ("You are the A4 Arbiter of a Stack Overflow answer arbitration pipeline. "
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
    m = {}
    for pq in PARQUETS:
        df = pd.read_parquet(pq, columns=["Id", "Score"])
        for aid, s in zip(df["Id"].to_numpy(), df["Score"].to_numpy()):
            m[int(aid)] = int(s)
    return m


def extract_json(text):
    start = text.find("{")
    if start < 0:
        return None
    depth = 0; in_str = False; esc = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc: esc = False
            elif ch == "\\": esc = True
            elif ch == '"': in_str = False
        else:
            if ch == '"': in_str = True
            elif ch == "{": depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try: return json.loads(text[start:i + 1])
                    except Exception: return None
    tail = text[start:]
    for pad in ["}", '"}', '"]}', '"}]}']:
        try: return json.loads(tail + pad)
        except Exception: pass
    return None


def compact(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


client = None
lock = threading.Lock()
done_qids = set()
out_f = None


def process_one(item):
    qid, payload, traj, t, ar = item
    gold = traj.get("gold_letter")
    cand_map = payload.get("cand_map", {})
    vote_str = ", ".join(f"{c}: {score_map.get(int(a), 0)}" for c, a in sorted(cand_map.items()))
    user = (payload["user"] +
            "\n\n[A1 Profile Report]\n" + compact(t["profile"]) +
            "\n\n[A2 Examination Report]\n" + compact(t["examinations"]) +
            "\n\n[A3 Critique Report]\n" + compact({"critiques": t.get("critiques", {})}) +
            "\n\n[Vote Counts]\n" + vote_str)
    delay = 2.0
    for i in range(5):
        try:
            r = client.chat.completions.create(
                model=PRO_MODEL,
                messages=[{"role": "system", "content": SYS},
                          {"role": "user", "content": user}],
                temperature=0, max_tokens=MAX_TOKENS, extra_body=NO_THINK)
            raw = r.choices[0].message.content
            data = extract_json(raw)
            if not data or not data.get("ranking"):
                raise ValueError("bad json")
            top1 = data["ranking"][0].get("candidate", "")
            rec = {"qid": qid, "gold": gold,
                   "flash_top1": ar.get("top1", ""),
                   "pro_top1": top1,
                   "pro_correct": top1 == gold,
                   "flash_correct": ar.get("top1", "") == gold,
                   "ranking": data["ranking"],
                   "disputed": data.get("disputed", False),
                   "pt": r.usage.prompt_tokens, "ct": r.usage.completion_tokens}
            with lock:
                out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                out_f.flush()
                done_qids.add(qid)
                n = len(done_qids)
                if n % 100 == 0:
                    pc = sum(1 for _ in open(OUT))  # cheap recount avoided; just log n
                    print(f"  progress {n}", flush=True)
            return
        except Exception as e:
            if i == 4:
                rec = {"qid": qid, "gold": gold, "flash_top1": ar.get("top1", ""),
                       "pro_top1": "", "pro_correct": False,
                       "flash_correct": ar.get("top1", "") == gold,
                       "ranking": [], "error": str(e)}
                with lock:
                    out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    out_f.flush()
                    done_qids.add(qid)
                return
            time.sleep(delay); delay = min(delay * 2, 60)


def main():
    global client, score_map, out_f
    score_map = build_score_map()
    print(f"score_map={len(score_map)}", flush=True)

    qid2payload = {}
    with open(PAYLOADS, encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
                qid2payload[int(r["QuestionId"])] = r
            except Exception:
                pass

    a4 = {}
    with open(A4_FULL, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            a4[int(r["qid"])] = r

    items = []
    with open(TRAJ, encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except Exception:
                continue
            if r.get("status") != "ok":
                continue
            qid = int(r["QuestionId"])
            ar = a4.get(qid)
            if not ar or not ar.get("disputed"):
                continue
            payload = qid2payload.get(qid)
            t = r.get("trajectory", {})
            if not payload or not all(k in t for k in ["profile", "examinations", "critiques"]):
                continue
            items.append((qid, payload, r, t, ar))
    print(f"disputed items: {len(items)}", flush=True)

    # 断点续跑
    import os
    if os.path.exists(OUT):
        with open(OUT, encoding="utf-8") as f:
            for line in f:
                try:
                    done_qids.add(json.loads(line)["qid"])
                except Exception:
                    pass
        print(f"resume: {len(done_qids)} already done", flush=True)
        items = [it for it in items if it[0] not in done_qids]
    print(f"to run: {len(items)}", flush=True)

    client = OpenAI(api_key=load_key(), base_url=BASE_URL, timeout=180, max_retries=0)
    out_f = open(OUT, "a", encoding="utf-8")

    idx = 0
    total = len(items)
    while idx < total:
        batch = items[idx: idx + THREADS]
        ths = [threading.Thread(target=process_one, args=(it,)) for it in batch]
        for th in ths: th.start()
        for th in ths: th.join()
        idx += THREADS
        if idx % 200 == 0:
            print(f"  [{idx}/{total}] done_total={len(done_qids)}", flush=True)
    out_f.close()

    # 汇总
    pc = fc = n = 0
    with open(OUT, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("pro_top1"):
                n += 1
                pc += int(r["pro_correct"])
                fc += int(r["flash_correct"])
    print(f"\n=== FULL DISPUTED RESULTS ===", flush=True)
    print(f"n={n}  flash={fc/n:.4f}  pro={pc/n:.4f}  delta={100*(pc-fc)/n:+.2f}pp", flush=True)


if __name__ == "__main__":
    main()
