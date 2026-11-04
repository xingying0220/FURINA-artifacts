"""无 accepted 评测集小实验：100 题端到端 pipeline
- 输入: no_accepted_eval_1000.jsonl（取前 100 题）
- 流程: A1 → A2 → A3 → A4（票数版，独立 4 calls per question）
- 输出: A4 top1 + vote_top1 + 场景分类（零票/同票/票数有指向）
- 用途: 算分歧率，挑 100 题做人工 gold 标注
"""
import json, os, time
from openai import OpenAI
from concurrent.futures import ThreadPoolExecutor, as_completed

ENV_FILE = "/root/autodl-tmp/.env"
MODEL = "deepseek-flash"
BASE_URL = "https://api.deepseek.com"
MAX_TOKENS = 4096
NO_THINK = {"thinking": {"type": "disabled"}}
WORKERS = 10
IN_FILE = "/root/autodl-tmp/no_accepted_eval_1000.jsonl"
OUT_FILE = "/root/autodl-tmp/no_accepted_a4_results_1000.jsonl"
N = 1000  # 全量 1000 题

COMMON = ("HARD RULES: votes, posting time, answer order and answer length are never evidence; "
          "do not invent APIs, versions or behaviors not stated in the input. Be extremely terse; "
          "this is machine-reading data, not prose. Return exactly one compact JSON object, no fences, no extra text. ")

SYS_A1 = ("You are the A1 Profiler of a Stack Overflow answer arbitration pipeline. "
          "Given the question, profile intent, explicit/strongly-implied version constraints, success criteria, "
          "possible X-Y problem; all grounded in the question; one quoted evidence <=15 words. "
          + COMMON +
          'Schema: {"profile": {"intent_type": "bug_fix|how_to|conceptual|code_review|other", '
          '"version_constraints": [], "success_criteria": "...", "xy_problem_suspected": false, '
          '"evidence": "...", "confidence": "high|medium|low"}}')

SYS_A2 = ("You are the A2 Examiner of a Stack Overflow answer arbitration pipeline. "
          "Given the question, candidates and the A1 profile report, examine EACH candidate: "
          "code_verifiable = pass|fail|unverifiable; at most 2 issues, each <=12 words with a short quoted snippet; "
          "version_consistency <=10 words. "
          + COMMON +
          'Schema: {"examinations": {"X": {"code_verifiable": "pass|fail|unverifiable", "issues": [], '
          '"version_consistency": ""}}}')

SYS_A3 = ("You are the A3 Devil's Advocate of a Stack Overflow answer arbitration pipeline. "
          "Given the question, candidates, A1 profile and A2 examinations, score EACH candidate on: "
          "A timeliness, B generality, C depth/WHY, D completeness/failure modes, E alternatives, F sycophancy "
          "as integers 1-5. Give evidence only for scores other than 3, each <=10 words; "
          "no evidence means the score must be 3. top_concern <=15 words. "
          + COMMON +
          'Schema: {"critiques": {"X": {"scores": {"A": 1, "B": 1, "C": 1, "D": 1, "E": 1, "F": 1}, '
          '"evidence": {"A": ""}, "top_concern": ""}}}')

# A4 票数先验版（与 test_a4_votes_full.py 对齐）
SYS_A4_VOTES = ("You are the A4 Arbiter of a Stack Overflow answer arbitration pipeline. "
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


def build_user_text(payload):
    """构造与原 payload['user'] 格式一致的 user text"""
    parts = [f"Title: {payload['question_title']}",
             f"Tags: {payload['tags']}",
             "Question body:",
             payload["question_body"],
             "",
             "Candidate answers:"]
    for letter in sorted(payload["answer_bodies"].keys()):
        parts.append(f"\n[{letter}]")
        parts.append(payload["answer_bodies"][letter])
    return "\n".join(parts)


def process_one(args):
    idx, payload, client = args
    qid = payload["QuestionId"]
    cand_map = payload["cand_map"]
    answer_scores = payload["answer_scores"]

    # 票数基线
    scores_list = [(c, answer_scores.get(c, 0)) for c in sorted(answer_scores.keys())]
    max_score = max(s for _, s in scores_list)
    top_count = sum(1 for _, s in scores_list if s == max_score)
    vote_top1 = sorted([c for c, s in scores_list if s == max_score])[0]  # tie-break A

    if max_score == 0:
        scenario = "zero_vote"
    elif top_count > 1:
        scenario = "tied_vote"
    elif vote_top1:  # 永远 true，分类用 clear
        scenario = "clear"  # 后续再分 correct/wrong，但无 gold，统称 clear
    else:
        scenario = "clear"

    user_text = build_user_text(payload)
    vote_str = ", ".join(f"{c}: {answer_scores.get(c, 0)}" for c in sorted(answer_scores.keys()))

    pt_total, ct_total = 0, 0
    try:
        # A1
        raw, pt, ct = chat(client, [
            {"role": "system", "content": SYS_A1},
            {"role": "user", "content": user_text},
        ])
        pt_total += pt; ct_total += ct
        a1 = extract_json(raw)
        if not a1 or "profile" not in a1:
            return {"qid": qid, "error": "A1 parse failed", "vote_top1": vote_top1, "scenario": scenario}

        # A2
        a2_user = user_text + "\n\n[A1 Profile Report]\n" + compact(a1["profile"])
        raw, pt, ct = chat(client, [
            {"role": "system", "content": SYS_A2},
            {"role": "user", "content": a2_user},
        ])
        pt_total += pt; ct_total += ct
        a2 = extract_json(raw)
        if not a2 or "examinations" not in a2:
            return {"qid": qid, "error": "A2 parse failed", "vote_top1": vote_top1, "scenario": scenario}

        # A3
        a3_user = a2_user + "\n\n[A2 Examination Report]\n" + compact(a2["examinations"])
        raw, pt, ct = chat(client, [
            {"role": "system", "content": SYS_A3},
            {"role": "user", "content": a3_user},
        ])
        pt_total += pt; ct_total += ct
        a3 = extract_json(raw)
        if not a3 or "critiques" not in a3:
            return {"qid": qid, "error": "A3 parse failed", "vote_top1": vote_top1, "scenario": scenario}

        # A4 票数版
        a4_user = a3_user + "\n\n[A3 Critique Report]\n" + compact({"critiques": a3["critiques"]}) + \
                  "\n\n[Vote Counts]\n" + vote_str
        raw, pt, ct = chat(client, [
            {"role": "system", "content": SYS_A4_VOTES},
            {"role": "user", "content": a4_user},
        ])
        pt_total += pt; ct_total += ct
        a4 = extract_json(raw)
        a4_top1 = ""
        ranking = []
        if a4 and "ranking" in a4 and a4["ranking"]:
            a4_top1 = a4["ranking"][0].get("candidate", "")
            ranking = a4["ranking"]

        agree = (a4_top1 == vote_top1) if a4_top1 else False

        return {
            "qid": qid, "scenario": scenario, "vote_top1": vote_top1,
            "a4_top1": a4_top1, "agree": agree, "max_score": max_score,
            "ranking": ranking, "pt": pt_total, "ct": ct_total,
            "answer_count": payload["answer_count"],
        }
    except Exception as e:
        return {"qid": qid, "error": str(e), "vote_top1": vote_top1, "scenario": scenario,
                "pt": pt_total, "ct": ct_total}


def main():
    print(f"loading {IN_FILE}...", flush=True)
    payloads = []
    with open(IN_FILE, encoding="utf-8") as f:
        for line in f:
            payloads.append(json.loads(line))
    payloads = payloads[:N]
    print(f"  using {len(payloads)} items", flush=True)

    client = OpenAI(api_key=load_key(), base_url=BASE_URL, timeout=120, max_retries=0)

    # 断点续跑
    done_qids = set()
    if os.path.exists(OUT_FILE):
        with open(OUT_FILE, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                    done_qids.add(int(r["qid"]))
                except Exception:
                    pass
        print(f"resume: {len(done_qids)} already done", flush=True)
    payloads = [p for p in payloads if p["QuestionId"] not in done_qids]
    print(f"todo: {len(payloads)}", flush=True)

    out_f = open(OUT_FILE, "a", encoding="utf-8")
    args_list = [(i, p, client) for i, p in enumerate(payloads)]

    t0 = time.time()
    done = 0
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futures = {ex.submit(process_one, a): a[0] for a in args_list}
        for fut in as_completed(futures):
            try:
                r = fut.result()
                out_f.write(json.dumps(r, ensure_ascii=False) + "\n")
                out_f.flush()
                done += 1
                if done % 10 == 0:
                    elapsed = time.time() - t0
                    print(f"  [{done}/{len(payloads)}] elapsed={elapsed:.0f}s", flush=True)
            except Exception as e:
                print(f"  error: {e}", flush=True)
    out_f.close()

    # 汇总
    agree = 0; disagree = 0; err = 0
    zero = 0; tied = 0; clear = 0
    pt_sum = 0; ct_sum = 0
    with open(OUT_FILE, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if "error" in r:
                err += 1
                continue
            if r["scenario"] == "zero_vote": zero += 1
            elif r["scenario"] == "tied_vote": tied += 1
            else: clear += 1
            if r["agree"]: agree += 1
            else: disagree += 1
            pt_sum += r.get("pt", 0)
            ct_sum += r.get("ct", 0)

    total = agree + disagree + err
    print(f"\n=== Results ({total} items) ===", flush=True)
    print(f"  zero_vote: {zero}", flush=True)
    print(f"  tied_vote: {tied}", flush=True)
    print(f"  clear (max score): {clear}", flush=True)
    print(f"  A4==Vote (agree): {agree}", flush=True)
    print(f"  A4!=Vote (disagree): {disagree}", flush=True)
    print(f"  errors: {err}", flush=True)
    print(f"  cost: pt={pt_sum} ct={ct_sum} ~¥{pt_sum/1e6*1 + ct_sum/1e6*4:.2f}", flush=True)
    print(f"  分歧率（待人工标注）: {disagree}/{agree+disagree} = {disagree/max(agree+disagree,1)*100:.1f}%", flush=True)


if __name__ == "__main__":
    main()
