#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""A4 prompt v2 门槛测试：margin 感知 + 强制推翻举证 + few-shot
对比：A4 票数 v1（SYS_NEW 原班） vs A4 票数 v2（改版）
随机 200 题 seed=42，与之前门槛测试同抽样
"""
import json, time, random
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

# v1: 现有票数版
SYS_V1 = ("You are the A4 Arbiter of a Stack Overflow answer arbitration pipeline. "
          "Given the question, candidates, vote counts, and the A1/A2/A3 reports, rank candidates by p_best summing to 1.0. "
          "Use vote counts as a prior; use the three reports to confirm or override the prior when evidence is strong. "
          "reason <=12 words each. disputed=true iff top two p_best differ by <0.15. "
          "HARD RULES: posting time, answer order and answer length are never evidence; "
          "do not invent APIs, versions or behaviors not stated in the input. Be extremely terse; "
          "this is machine-reading data, not prose. Return exactly one compact JSON object, no fences, no extra text. "
          'Schema: {"ranking": [{"candidate": "X", "p_best": 0.0, "reason": ""}], '
          '"disputed": false, "dispute_reason": ""}')

# v2: margin 感知 + 强制推翻举证
SYS_V2 = ("You are the A4 Arbiter of a Stack Overflow answer arbitration pipeline. "
          "Given the question, candidates, vote counts (with margin and total), and the A1/A2/A3 reports, "
          "rank candidates by p_best summing to 1.0.\n"
          "VOTE PRIOR POLICY:\n"
          "- margin>=5 and total>=10: strong consensus. Follow the top-voted candidate unless reports show a fatal flaw "
          "(wrong API, broken logic, fails the stated requirement).\n"
          "- margin 1-4 or total<10: weak signal. Weigh reports freely.\n"
          "- margin=0 (tie) or all zero votes: votes carry no signal. Decide purely on reports and content.\n"
          "OVERRIDE RULE: to rank a non-top-voted candidate first, you MUST fill override_evidence citing one concrete "
          "defect from the A2/A3 reports. If you cannot cite one, follow the votes.\n"
          "HARD RULES: posting time, answer order and answer length are never evidence; "
          "do not invent APIs, versions or behaviors not stated in the input. Be extremely terse; "
          "this is machine-reading data, not prose. Return exactly one compact JSON object, no fences, no extra text. "
          'Schema: {"ranking": [{"candidate": "X", "p_best": 0.0, "reason": ""}], '
          '"override_evidence": "", "disputed": false, "dispute_reason": ""}')

# few-shot 示例（浓缩版，放在 user 消息开头）
FEWSHOT = """[Example 1] Votes: A:32, B:1 (margin: +31, total: 33). Reports note B is slightly cleaner style but A works.
Correct: rank A first. Strong consensus; style is not a fatal flaw.

[Example 2] Votes: A:2, B:1 (margin: +1, total: 3). A2 report: A uses removed-in-v3 API. B is correct.
Correct: rank B first, override_evidence="A2: A uses removed API".

[Example 3] Votes: A:5, B:5 (margin: 0). Tie; decide purely on reports and content.

"""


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
    # 截断 JSON 自动补全
    tail = text[start:]
    for pad in ["}", '"}', '"]}', '"}]}']:
        try:
            return json.loads(tail + pad)
        except Exception:
            pass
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


def vote_block(cand_map, score_map, with_margin):
    vs = {c: score_map.get(int(a), 0) for c, a in cand_map.items()}
    order = sorted(vs, key=lambda c: (-vs[c], c))
    if not with_margin:
        return ", ".join(f"{c}: {vs[c]}" for c in sorted(vs))
    vmax = vs[order[0]]
    v2 = vs[order[1]] if len(order) > 1 else 0
    margin = vmax - v2
    total = sum(vs.values())
    parts = ", ".join(f"{c}: {vs[c]} votes" for c in sorted(vs))
    return f"{parts} (margin: +{margin}, total: {total})"


def main():
    N = 200
    print("loading score map...", flush=True)
    score_map = build_score_map()

    qid2payload = {}
    with open(PAYLOADS, encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
                qid2payload[int(r["QuestionId"])] = r
            except Exception:
                pass
    print(f"payloads: {len(qid2payload)}", flush=True)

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
    print(f"sampled {len(items)} (seed=42)", flush=True)

    # 票数基线
    vote_correct = 0
    for qid, payload, traj, t in items:
        gold = traj.get("gold_letter")
        cand_map = payload.get("cand_map", {})
        best, bs = None, -999
        for c, aid in sorted(cand_map.items()):
            s = score_map.get(int(aid), 0)
            if s > bs:
                bs, best = s, c
        if best == gold:
            vote_correct += 1
    print(f"vote baseline: {vote_correct}/{len(items)} = {vote_correct/len(items):.4f}", flush=True)

    client = OpenAI(api_key=load_key(), base_url=BASE_URL, timeout=120, max_retries=0)

    results = {"v1": {"correct": 0, "total": 0, "overrides": 0, "ovr_correct": 0, "p": 0, "c": 0},
               "v2": {"correct": 0, "total": 0, "overrides": 0, "ovr_correct": 0, "p": 0, "c": 0}}

    for idx, (qid, payload, traj, t) in enumerate(items):
        user_text = payload["user"]
        gold = traj.get("gold_letter")
        cand_map = payload.get("cand_map", {})
        vs = {c: score_map.get(int(a), 0) for c, a in cand_map.items()}
        vote_top = sorted(vs, key=lambda c: (-vs[c], c))[0]

        prof = compact(t["profile"])
        exam = compact(t["examinations"])
        crit = compact({"critiques": t.get("critiques", {})})

        base = (user_text + "\n\n[A1 Profile Report]\n" + prof +
                "\n\n[A2 Examination Report]\n" + exam +
                "\n\n[A3 Critique Report]\n" + crit)

        u_v1 = base + "\n\n[Vote Counts]\n" + vote_block(cand_map, score_map, False)
        u_v2 = FEWSHOT + base + "\n\n[Vote Counts]\n" + vote_block(cand_map, score_map, True)

        for label, sys_p, u in [("v1", SYS_V1, u_v1), ("v2", SYS_V2, u_v2)]:
            try:
                raw, pt, ct = chat(client, [
                    {"role": "system", "content": sys_p},
                    {"role": "user", "content": u},
                ])
                data = extract_json(raw)
                if data and data.get("ranking"):
                    top1 = data["ranking"][0].get("candidate", "")
                    R = results[label]
                    R["total"] += 1
                    if top1 == gold:
                        R["correct"] += 1
                    if top1 != vote_top:
                        R["overrides"] += 1
                        if top1 == gold:
                            R["ovr_correct"] += 1
                    R["p"] += pt
                    R["c"] += ct
            except Exception as e:
                print(f"  Q{qid} {label} error: {e}", flush=True)

        if (idx + 1) % 40 == 0:
            v1, v2 = results["v1"], results["v2"]
            print(f"  [{idx+1}/{len(items)}] v1={v1['correct']}/{v1['total']} "
                  f"v2={v2['correct']}/{v2['total']}", flush=True)

    print("\n=== RESULTS (200 random items, seed=42) ===", flush=True)
    print(f"vote baseline: {vote_correct/len(items):.4f}", flush=True)
    for label in ["v1", "v2"]:
        r = results[label]
        acc = r["correct"] / r["total"] if r["total"] else 0
        cost = r["p"] / 1e6 * 1 + r["c"] / 1e6 * 4
        ovr_acc = r["ovr_correct"] / r["overrides"] if r["overrides"] else 0
        print(f"{label}: acc={acc:.4f} ({r['correct']}/{r['total']}) "
              f"overrides={r['overrides']} (acc={ovr_acc:.3f}) cost~¥{cost:.2f}", flush=True)

    with open("/root/autodl-tmp/a4_v2_gate_test.json", "w") as f:
        json.dump({"vote": vote_correct / len(items),
                   "v1": results["v1"], "v2": results["v2"]}, f, indent=1)
    print("saved /root/autodl-tmp/a4_v2_gate_test.json", flush=True)


if __name__ == "__main__":
    main()
