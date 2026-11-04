#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""教师轨迹重生成（含检索注入）
- 输入: teacher_trajectories_t3.jsonl（保留 A1 profile 不重生成）
- 流程: 对每题做 BGE-M3+FAISS 检索 top-3，重生成 A2/A3/A4
- 输出: teacher_trajectories_t3_retrieval.jsonl
- 注意：A1 profile 不变（绝不注入 A1）；只重生成 A2/A3/A4 注入 cases 后的报告
- 教师模型 deepseek-flash，temperature=0
"""
import os, sys, json, time, argparse, hashlib

ENV_FILE = "/root/autodl-tmp/.env"
MODEL = "deepseek-flash"
BASE_URL = "https://api.deepseek.com"
MAX_TOKENS = 6144
NO_THINK = {"thinking": {"type": "disabled"}}

IN_TRAJ = "/root/autodl-tmp/teacher_trajectories_t3.jsonl"
PAYLOADS = "/root/autodl-tmp/teacher_payloads.jsonl"
OUT = "/root/autodl-tmp/teacher_trajectories_t3_retrieval.jsonl"
SKIP_EXIST = True  # 断点续跑

# 复用现有 prompt（与 prepare_sft_data_t3.py 对齐）
COMMON = ("HARD RULES: votes, posting time, answer order and answer length are never evidence; "
          "do not invent APIs, versions or behaviors not stated in the input. Be extremely terse; "
          "this is machine-reading data, not prose. Return exactly one compact JSON object, no fences, no extra text. ")

SYS = {
    "A2": ("You are the A2 Examiner of a Stack Overflow answer arbitration pipeline. "
           "Given the question, candidates and the A1 profile report, examine EACH candidate: "
           "code_verifiable = pass|fail|unverifiable; at most 2 issues, each <=12 words with a short quoted snippet; "
           "version_consistency <=10 words. "
           + COMMON +
           'Schema: {"examinations": {"X": {"code_verifiable": "pass|fail|unverifiable", "issues": [], '
           '"version_consistency": ""}}}'),
    "A3": ("You are the A3 Devil's Advocate of a Stack Overflow answer arbitration pipeline. "
           "Given the question, candidates, A1 profile and A2 examinations, score EACH candidate on: "
           "A timeliness, B generality, C depth/WHY, D completeness/failure modes, E alternatives, F sycophancy "
           "as integers 1-5. Give evidence only for scores other than 3, each <=10 words; "
           "no evidence means the score must be 3. top_concern <=15 words. "
           + COMMON +
           'Schema: {"critiques": {"X": {"scores": {"A": 1, "B": 1, "C": 1, "D": 1, "E": 1, "F": 1}, '
           '"evidence": {"A": ""}, "top_concern": ""}}}'),
    "A4": ("You are the A4 Arbiter of a Stack Overflow answer arbitration pipeline. "
           "Given the question, candidates and the A1/A2/A3 reports, rank candidates by p_best summing to 1.0 "
           "using only the three reports; reason <=12 words each. "
           "disputed=true iff top two p_best differ by <0.15. "
           + COMMON +
           'Schema: {"ranking": [{"candidate": "X", "p_best": 0.0, "reason": ""}], '
           '"disputed": false, "dispute_reason": ""}'),
}


def load_key():
    with open(ENV_FILE) as f:
        for line in f:
            if line.startswith("DEEPSEEK_API_KEY="):
                return line.strip().split("=", 1)[1]
    raise SystemExit("DEEPSEEK_API_KEY missing")


def compact(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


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


def chat(client, messages, max_tokens=MAX_TOKENS, tries=6):
    delay = 2.0
    last = None
    for i in range(tries):
        try:
            r = client.chat.completions.create(
                model=MODEL, messages=messages, temperature=0, max_tokens=max_tokens,
                extra_body=NO_THINK,
            )
            c = r.choices[0]
            return c.message.content, r.usage.prompt_tokens, r.usage.completion_tokens, c.finish_reason
        except Exception as e:
            last = e
            if i == tries - 1:
                break
            time.sleep(delay)
            delay = min(delay * 2, 60.0)
    raise last


def robust_call(client, messages, tag, tokens):
    """单次调用 + 一次重试（JSON 解析失败时）"""
    raw, pt, ct, finish = chat(client, messages)
    data = extract_json(raw)
    if data is None:
        retry_msgs = messages + [
            {"role": "assistant", "content": raw if finish != "length" else raw[:3000]},
            {"role": "user", "content": "Your previous JSON was incomplete or invalid. Re-output the SAME result as ONE compact JSON object following the schema; no prose, no fences."},
        ]
        raw2, pt2, ct2, _ = chat(retry_msgs, max_tokens=6144, tries=3)
        data = extract_json(raw2)
        pt += pt2
        ct += ct2
    tokens[tag] = {"prompt": pt, "completion": ct}
    return data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 题，0=全部")
    ap.add_argument("--in_traj", type=str, default=IN_TRAJ)
    ap.add_argument("--out", type=str, default=OUT)
    args = ap.parse_args()

    # 加载 payloads（QuestionId -> user）
    qid2user = {}
    with open(PAYLOADS, encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
                qid2user[int(r["QuestionId"])] = r
            except Exception:
                continue
    print(f"payloads={len(qid2user)}", flush=True)

    # 加载检索器
    from retriever import Retriever, build_injection_text
    print("[regen] loading Retriever...", flush=True)
    retriever = Retriever()

    # 断点续跑
    done_qids = set()
    if SKIP_EXIST and os.path.exists(args.out):
        with open(args.out, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                    if r.get("status") == "ok":
                        done_qids.add(int(r["QuestionId"]))
                except Exception:
                    pass
        print(f"[regen] resume: {len(done_qids)} already done", flush=True)

    # 输出（追加模式）
    out_f = open(args.out, "a", encoding="utf-8")

    from openai import OpenAI
    client = OpenAI(api_key=load_key(), base_url=BASE_URL, timeout=180, max_retries=0)

    n_in = 0
    n_ok = 0
    n_skip = 0
    t_start = time.time()
    with open(args.in_traj, encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except Exception:
                continue
            if r.get("status") != "ok":
                continue
            n_in += 1
            if args.limit and n_in > args.limit:
                break

            qid = int(r["QuestionId"])
            if qid in done_qids:
                n_skip += 1
                continue

            t = r.get("trajectory") or {}
            prof = t.get("profile")
            if not prof:
                continue
            user_item = qid2user.get(qid)
            if not user_item:
                continue
            user_text = user_item["user"]

            # 检索（仅用 title+tags）
            try:
                cases = retriever.retrieve(user_item)
            except Exception as e:
                print(f"[regen] Q{qid} retrieve failed: {e}", flush=True)
                cases = []
            cases_text = build_injection_text(cases)

            tokens = {}
            try:
                # A2: 输入 = user + A1 profile + cases
                a2_user = user_text + "\n\n[A1 Profile Report]\n" + compact(prof) + cases_text
                a2_data = robust_call(client, [
                    {"role": "system", "content": SYS["A2"]},
                    {"role": "user", "content": a2_user},
                ], "a2", tokens)
                if a2_data is None or "examinations" not in a2_data:
                    raise RuntimeError(f"A2 failed Q{qid}")

                # A3: 输入 = user + A1 + A2 + cases
                a3_user = (user_text + "\n\n[A1 Profile Report]\n" + compact(prof)
                           + "\n\n[A2 Examination Report]\n" + compact(a2_data["examinations"])
                           + cases_text)
                a3_data = robust_call(client, [
                    {"role": "system", "content": SYS["A3"]},
                    {"role": "user", "content": a3_user},
                ], "a3", tokens)
                if a3_data is None or "critiques" not in a3_data:
                    raise RuntimeError(f"A3 failed Q{qid}")

                # A4: 输入 = user + A1 + A2 + A3 + cases
                a4_user = (user_text + "\n\n[A1 Profile Report]\n" + compact(prof)
                           + "\n\n[A2 Examination Report]\n" + compact(a2_data["examinations"])
                           + "\n\n[A3 Critique Report]\n" + compact(a3_data["critiques"])
                           + cases_text)
                a4_data = robust_call(client, [
                    {"role": "system", "content": SYS["A4"]},
                    {"role": "user", "content": a4_user},
                ], "a4", tokens)
                if a4_data is None or "ranking" not in a4_data:
                    raise RuntimeError(f"A4 failed Q{qid}")

                # 计算教师新 top1 是否对 gold
                gold = r.get("gold_letter")
                ranking = a4_data.get("ranking") or []
                top = ranking[0].get("candidate") if ranking else None
                correct = (top == gold)

                # 复制原 meta，覆盖 trajectory + retrieved_cases
                new_rec = dict(r)
                new_rec["trajectory"] = {
                    "profile": prof,  # 保留原 A1
                    "examinations": a2_data["examinations"],
                    "critiques": a3_data["critiques"],
                    "ranking": a4_data.get("ranking", []),
                    "disputed": bool(a4_data.get("disputed", False)),
                    "dispute_reason": a4_data.get("dispute_reason", ""),
                }
                new_rec["retrieved_cases"] = cases
                new_rec["teacher_top_letter"] = top
                new_rec["gold_agreement"] = correct
                new_rec["regen_model"] = MODEL
                new_rec["tokens"] = tokens
                out_f.write(json.dumps(new_rec, ensure_ascii=False) + "\n")
                out_f.flush()
                n_ok += 1
                done_qids.add(qid)
                tp = sum(v["prompt"] for v in tokens.values())
                tc = sum(v["completion"] for v in tokens.values())
                rate = n_ok / max(1, time.time() - t_start) * 3600
                print(f"[regen] Q{qid} ok: top={top} gold={gold} {'✓' if correct else '✗'} "
                      f"cases={len(cases)} pt={tp} ct={tc} rate={rate:.1f}/h done={n_ok}/{n_in}", flush=True)
            except Exception as e:
                print(f"[regen] Q{qid} FAILED: {e}", flush=True)
                err_rec = {"status": "error", "QuestionId": qid, "error": str(e)[:200]}
                out_f.write(json.dumps(err_rec, ensure_ascii=False) + "\n")
                out_f.flush()

    out_f.close()
    elapsed = time.time() - t_start
    print(f"[regen] DONE in {elapsed:.0f}s: in={n_in} ok={n_ok} skip={n_skip}", flush=True)


if __name__ == "__main__":
    main()
