#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""争议题升级门槛测试：disputed 题用 deepseek-v4-pro 重判
对照组：flash 的 A4 结果已在 a4_votes_full_results.jsonl（免费复用）
实验组：同 prompt（SYS v1 票数版）换 pro 模型
随机抽 150 道 disputed 题
"""
import json, time, random
import pandas as pd
from openai import OpenAI

ENV_FILE = "/root/autodl-tmp/.env"
BASE_URL = "https://api.deepseek.com"
PRO_MODEL = "deepseek-v4-pro"
MAX_TOKENS = 2048
NO_THINK = {"thinking": {"type": "disabled"}}

PAYLOADS = "/root/autodl-tmp/teacher_payloads.jsonl"
TRAJ = "/root/autodl-tmp/teacher_trajectories_t3_retrieval.jsonl"
A4_FULL = "/root/autodl-tmp/a4_votes_full_results.jsonl"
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


def chat(client, messages, tries=5):
    delay = 2.0
    for i in range(tries):
        try:
            r = client.chat.completions.create(
                model=PRO_MODEL, messages=messages, temperature=0,
                max_tokens=MAX_TOKENS, extra_body=NO_THINK)
            return r.choices[0].message.content, r.usage.prompt_tokens, r.usage.completion_tokens
        except Exception:
            if i == tries - 1: raise
            time.sleep(delay); delay = min(delay * 2, 60)


def compact(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def main():
    N = 150
    print("loading...", flush=True)
    score_map = build_score_map()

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
    print(f"disputed items available: {len(items)}", flush=True)
    random.seed(42)
    items = random.sample(items, min(N, len(items)))
    print(f"sampled {len(items)}", flush=True)

    client = OpenAI(api_key=load_key(), base_url=BASE_URL, timeout=180, max_retries=0)

    flash_c = pro_c = tot = 0
    vote_c = 0
    agree = 0
    pt_sum = ct_sum = 0
    detail = []
    for idx, (qid, payload, traj, t, ar) in enumerate(items):
        gold = traj.get("gold_letter")
        cand_map = payload.get("cand_map", {})
        vote_str = ", ".join(f"{c}: {score_map.get(int(a), 0)}" for c, a in sorted(cand_map.items()))
        flash_top = ar.get("top1", "")

        vs = {c: score_map.get(int(a), 0) for c, a in cand_map.items()}
        vote_top = sorted(vs, key=lambda c: (-vs[c], c))[0]

        user = (payload["user"] +
                "\n\n[A1 Profile Report]\n" + compact(t["profile"]) +
                "\n\n[A2 Examination Report]\n" + compact(t["examinations"]) +
                "\n\n[A3 Critique Report]\n" + compact({"critiques": t.get("critiques", {})}) +
                "\n\n[Vote Counts]\n" + vote_str)
        try:
            raw, pt, ct = chat(client, [{"role": "system", "content": SYS},
                                        {"role": "user", "content": user}])
            pt_sum += pt; ct_sum += ct
            data = extract_json(raw)
            pro_top = data["ranking"][0]["candidate"] if data and data.get("ranking") else ""
        except Exception as e:
            print(f"  Q{qid} error: {e}", flush=True)
            pro_top = ""
        tot += 1
        flash_c += int(flash_top == gold)
        pro_c += int(pro_top == gold)
        vote_c += int(vote_top == gold)
        agree += int(pro_top == flash_top)
        detail.append({"qid": qid, "gold": gold, "flash": flash_top, "pro": pro_top,
                       "vote": vote_top})
        if (idx + 1) % 30 == 0:
            print(f"  [{idx+1}/{len(items)}] flash={flash_c}/{tot} pro={pro_c}/{tot} "
                  f"agree={agree/tot:.2f}", flush=True)

    print("\n=== RESULTS (disputed subset) ===", flush=True)
    print(f"flash acc: {flash_c}/{tot} = {flash_c/tot:.4f}", flush=True)
    print(f"pro   acc: {pro_c}/{tot} = {pro_c/tot:.4f}", flush=True)
    print(f"vote  acc: {vote_c}/{tot} = {vote_c/tot:.4f}", flush=True)
    print(f"pro-flash agree rate: {agree/tot:.4f}", flush=True)
    print(f"tokens: {pt_sum}+{ct_sum}", flush=True)

    with open("/root/autodl-tmp/pro_disputed_test.json", "w") as f:
        json.dump({"flash": flash_c, "pro": pro_c, "vote": vote_c, "n": tot,
                   "pt": pt_sum, "ct": ct_sum, "detail": detail}, f, indent=1)
    print("saved /root/autodl-tmp/pro_disputed_test.json", flush=True)


if __name__ == "__main__":
    main()
