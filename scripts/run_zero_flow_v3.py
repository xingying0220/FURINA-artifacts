#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""零回答帖完整流水线 v3（论文 LLM-as-a-Judge 标准 + GPT-4o 支持）

流程: A1画像 → BGE-M3检索top3 → A5起草(RAG) → A2/A3审查 → A4质量闸门(GPT-4o, 论文标准)

A4 评判标准模仿 Lei et al. 2025 "Never Come Up Empty" 的 LLM-as-a-Judge:
  - HELPFULNESS (1-10): 是否直接解决提问者问题
  - ACCURACY (1-10): 技术正确性（API/参数/行为是否真实）
  - LEVEL OF DETAIL (1-10): 解释充分性 + 代码完整性
  - CODE COMPLETENESS PENALTY: 不完整代码片段扣分
  - Overall = round((helpfulness + accuracy + detail) / 3)
  - pass = true iff overall >= 6 AND A2 code_verifiable != "fail"

用法:
  python run_zero_flow_v3.py --in question.json --out result.json
  python run_zero_flow_v3.py --in question.json --out result.json --judge_model gpt-4o
"""
import os, json, time, argparse, re, html

# ---- API 配置 ----
ENV_FILE = "/root/autodl-tmp/.env"
DEFAULT_MODEL = "deepseek-flash"
DEFAULT_BASE_URL = "https://api.deepseek.com"
QWEN_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"  # 阿里百炼 OpenAI 兼容端点
JUDGE_MODEL_DEFAULT = "deepseek-flash"  # 默认用 DeepSeek；--judge_model qwen-max / gpt-4o 切换
MAX_TOKENS = 6144
NO_THINK = {"thinking": {"type": "disabled"}}

# ---- 检索配置 ----
BGE_MODEL = "/root/autodl-tmp/models/bge-m3"
FAISS_PATH = "/root/autodl-tmp/faiss_index/bge_m3_train.faiss"
META_PATH = "/root/autodl-tmp/faiss_index/question_meta.parquet"
PAIRS = "/root/autodl-tmp/multi_splits/multi_train_pairs.parquet"
SIM_MIN = 0.6
TOPK = 3
CASE_CHARS = 700

# ==================== Prompts ====================

# A1-A3 共用 system prompt（与 eval_student_pipeline.py 对齐，单 call 做 A1 画像）
COMMON = ("HARD RULES: votes, posting time, answer order and answer length are never evidence; "
          "do not invent APIs, versions or behaviors not stated in the input. Be extremely terse; "
          "this is machine-reading data, not prose. Return exactly one compact JSON object, no fences, no extra text. ")

SYSTEM_PROMPT = (
    "You are a Stack Overflow answer arbitration engine impersonating sequential roles. "
    "Be extremely terse; this is machine-reading data, not prose.\n"
    "A1 Profiler: intent, explicit/strongly-implied version constraints, success criteria "
    "(distinguish the BLOCKING need: error gone / code runs / problem unblocked, "
    "from the IDEAL correct solution), possible X-Y problem; "
    "all grounded in the question; one quoted evidence <=15 words.\n"
    "A2 Examiner per candidate: code_verifiable = pass / fail / unverifiable; "
    "at most 2 issues, each <=12 words with a short quoted snippet; version_consistency <=10 words. "
    "STRONG CLAIM RULE: marking 'fail' for 'API does not exist', 'fails to compile', 'syntax error', "
    "'logic error' or 'wrong output' REQUIRES a verbatim quote from the answer proving the defect. "
    "FAIL SEVERITY: 'fail' is only for BLOCKING defects. Style/robustness/edge cases are non-blocking (stay 'pass').\n"
    "A3 Devil's Advocate per candidate: score 1-5 overall, weighing timeliness, generality, depth/WHY, "
    "completeness/failure modes, alternatives, sycophancy. One concise concern <=25 words.\n"
    + COMMON +
    'Schema: {"profile": {"intent_type": "bug_fix|how_to|conceptual|code_review|other", '
    '"version_constraints": [], "success_criteria": "...", "xy_problem_suspected": false, '
    '"evidence": "...", "confidence": "high|medium|low"}, '
    '"examinations": {"X": {"code_verifiable": "pass|fail|unverifiable", "issues": [], '
    '"version_consistency": ""}}, '
    '"critiques": {"X": {"score": 3, "concern": ""}}, '
    '"ranking": [{"candidate": "X", "p_best": 0.0, "reason": ""}], '
    '"disputed": false, "dispute_reason": ""}'
)

# A5 答案生成 prompt（RAG, 模仿论文 HyDE 理念：用检索案例锚定生成）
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

# A4 质量闸门 prompt（模仿论文 LLM-as-a-Judge 标准）
# 论文原始标准: helpfulness, accuracy, level of detail, code completeness penalty, 1-10 分
# 扩展: 结合 A2 code_verifiable 和 A3 critique 作为辅助信号
GATE_SYSTEM = (
    "You are the A4 quality gate for a generated answer to a zero-answer Stack Overflow question. "
    "Following the LLM-as-a-Judge methodology (Lei et al. 2025), evaluate the draft answer on three dimensions:\n\n"
    "1. HELPFULNESS (1-10): Does the answer directly address the user's question and resolve the blocker?\n"
    "   10 = perfectly resolves the stated need; 5 = partially addresses; 1 = irrelevant or wrong direction.\n"
    "   Consider A1's success_criteria: does the answer unblock the user's actual problem?\n\n"
    "2. ACCURACY (1-10): Is the answer technically correct? APIs, parameters, and behaviors must be real.\n"
    "   Cross-check against A2's code verification:\n"
    "   - If A2 marks 'fail' with a quoted defect: cap accuracy at 4.\n"
    "   - If A2 marks 'unverifiable': cap accuracy at 7 unless you can independently confirm correctness.\n"
    "   - If A2 marks 'pass': accuracy can reach 10 if no other issues found.\n"
    "   '# unverified' marks in the draft reduce accuracy: -1 per mark (min 1).\n\n"
    "3. LEVEL OF DETAIL (1-10): Is the explanation sufficient? Are code snippets complete?\n"
    "   - Deduct 2+ points if code snippets are incomplete (missing imports, unclosed blocks, truncated).\n"
    "   - Deduct 1 point if the explanation of why the fix works is missing or <2 sentences.\n"
    "   - Deduct 1 point if edge-case handling is absent for bug_fix questions.\n\n"
    "CODE COMPLETENESS PENALTY: If any code block is incomplete (missing imports, unclosed braces, "
    "truncated snippets), apply a penalty of -2 to the overall score.\n\n"
    "OVERALL SCORE = round((helpfulness + accuracy + detail) / 3), then apply code completeness penalty (min 1).\n"
    "pass = true iff overall >= 6 AND A2 code_verifiable != 'fail'.\n"
    "blockers: at most 3 items, each <=12 words, empty if pass.\n"
    "Be terse; this is machine-reading data. Return exactly one compact JSON object, no fences, no extra text.\n"
    'Schema: {"helpfulness": 7, "accuracy": 8, "detail": 7, "overall": 7, "pass": true, '
    '"blockers": [], "reason": "<=20 words"}'
)


# ==================== Utilities ====================

def load_key(name="DEEPSEEK_API_KEY"):
    with open(ENV_FILE) as f:
        for line in f:
            if line.startswith(name + "="):
                return line.strip().split("=", 1)[1]
    return os.environ.get(name, "")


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


def truncate(s, n):
    return s if len(s) <= n else s[:n] + f"\n...[truncated, {len(s)-n} more chars]"


def chat(client, messages, model, max_tokens=MAX_TOKENS, tries=6, use_no_think=True):
    delay = 2.0
    last = None
    for i in range(tries):
        try:
            kwargs = dict(model=model, messages=messages, temperature=0, max_tokens=max_tokens)
            if use_no_think:
                kwargs["extra_body"] = NO_THINK
            r = client.chat.completions.create(**kwargs)
            c = r.choices[0]
            return c.message.content, r.usage.prompt_tokens, r.usage.completion_tokens, c.finish_reason
        except Exception as e:
            last = e
            if i == tries - 1:
                break
            time.sleep(delay)
            delay = min(delay * 2, 60.0)
    raise last


def robust_call(client, messages, tag, model, tokens, use_no_think=True):
    raw, pt, ct, finish = chat(client, messages, model, use_no_think=use_no_think)
    data = extract_json(raw)
    if data is None:
        messages = messages + [
            {"role": "assistant", "content": raw if finish != "length" else raw[:3000]},
            {"role": "user", "content": "Your previous JSON was incomplete or invalid. Re-output the SAME result as ONE compact JSON object following the schema; no prose, no fences."},
        ]
        raw2, pt2, ct2, _ = chat(client, messages, model, max_tokens=6144, tries=3, use_no_think=use_no_think)
        data = extract_json(raw2)
        pt += pt2
        ct += ct2
    tokens[tag] = {"prompt": pt, "completion": ct}
    return data


def html_to_text(raw):
    if not isinstance(raw, str):
        return ""
    s = raw
    s = re.sub(r"(?is)<pre[^>]*>(.*?)</pre>", lambda m: "\n```\n" + re.sub(r"<[^>]+>", "", m.group(1)) + "\n```\n", s)
    s = re.sub(r"(?is)<code[^>]*>(.*?)</code>", lambda m: "`" + re.sub(r"<[^>]+>", "", m.group(1)) + "`", s)
    s = re.sub(r"(?is)<img[^>]*alt=[\"']([^\"']*)[\"'][^>]*>", r"[image: \1]", s)
    s = re.sub(r"(?is)<(li|p|br|h[1-6]|tr|div)[^>]*>", "\n", s)
    s = re.sub(r"<[^>]+>", "", s)
    s = html.unescape(s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    s = re.sub(r"[ \t]{2,}", " ", s)
    return s.strip()


_RETRIEVER_CTX = None


def init_retriever():
    """预加载 BGE/FAISS/meta/pairs（进程内一次），供批量循环复用。"""
    global _RETRIEVER_CTX
    if _RETRIEVER_CTX is not None:
        return _RETRIEVER_CTX
    import faiss, numpy as np, pandas as pd
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(BGE_MODEL, device="cpu")
    index = faiss.read_index(FAISS_PATH)
    meta = pd.read_parquet(META_PATH)
    pairs = pd.read_parquet(PAIRS, columns=["QuestionId", "AnswerId", "AnswerBody",
                                            "AcceptedAnswerId", "Title"])
    _RETRIEVER_CTX = (model, index, meta, pairs)
    return _RETRIEVER_CTX


def retrieve_cases(item, ctx=None):
    if ctx is None:
        ctx = init_retriever()
    model, index, meta, pairs = ctx
    q = item["title"] + " " + item.get("tags", "")
    emb = model.encode([q], normalize_embeddings=True).astype("float32")
    sims, idxs = index.search(emb, 12)
    hits = []
    seen = set()
    for sim, idx in zip(sims[0].tolist(), idxs[0].tolist()):
        if len(hits) >= TOPK:
            break
        if sim < SIM_MIN:
            break
        qid = int(meta.iloc[int(idx)]["QuestionId"])
        if qid in seen or qid == int(item["QuestionId"]):
            continue
        seen.add(qid)
        hits.append((qid, float(sim)))
    cases = []
    for qid, sim in hits:
        g = pairs[pairs["QuestionId"] == qid]
        if not len(g):
            continue
        acc = int(g["AcceptedAnswerId"].iloc[0])
        row = g[g["AnswerId"] == acc]
        body = html_to_text(row["AnswerBody"].iloc[0]) if len(row) else ""
        title = str(g["Title"].iloc[0])
        cases.append({"qid": qid, "sim": round(sim, 3), "title": title,
                      "accepted_excerpt": truncate(body, CASE_CHARS)})
    return cases


def format_cases(cases):
    if not cases:
        return "(no case with similarity >= 0.6 — mark version-sensitive details with `# unverified: <why>`)"
    lines = []
    for i, c in enumerate(cases, 1):
        lines.append(f"Retrieved case #{i} (solved, accepted answer, similarity {c['sim']}): "
                     f"{c['title']} --- Accepted answer excerpt: {c['accepted_excerpt']}")
    return "\n".join(lines)


# ==================== Main Pipeline ====================

def run_flow(item, args, gen_client, judge_client, judge_no_think, rctx, out_path):
    """对单个问题执行 A1→检索→A5→A2/A3→GATE 全流程，写 out_path。返回 bool。"""
    tokens = {}
    # --- 输入 schema 归一化（兼容 no_accepted_eval_1000 原始格式）---
    if "title" not in item:
        item["title"] = item.get("question_title", "")
    if "body_text" not in item:
        raw = item.get("body") or item.get("question_body", "")
        item["body_text"] = html_to_text(raw) if ("<" in raw and ">" in raw) else raw
    if "user" not in item:
        item["user"] = (f"Title: {item['title']}\nTags: {item.get('tags', '')}"
                        f"\nQuestion body:\n{item['body_text']}")
    qid = item["QuestionId"]
    print(f"[zero3] Q{qid} title={item['title'][:60]}", flush=True)

    # ---- A1: Profile (no retrieval cases) ----
    msgs1 = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": item["user"]}]
    traj1 = robust_call(gen_client, msgs1, "a1", args.gen_model, tokens)
    if traj1 is None:
        print(f"[zero3] Q{qid} A1 unparseable, skip", flush=True)
        return False
    profile = traj1.get("profile", {})
    print(f"[zero3] A1 ok: intent={profile.get('intent_type')} conf={profile.get('confidence')}", flush=True)

    # ---- BGE-M3 Retrieval (sim>=0.6, top-3) ----
    cases = retrieve_cases(item, rctx)
    for c in cases:
        print(f"[zero3] case: Q{c['qid']} sim={c['sim']} {c['title'][:50]}", flush=True)

    # ---- A5: Generate answer (RAG, grounded in retrieved cases) ----
    a5_user = A5_USER.format(
        title=item["title"],
        question_body=item.get("body_text", item.get("body", "")),
        top3_cases=format_cases(cases),
    )
    raw_draft, pt, ct, _ = chat(gen_client, [
        {"role": "system", "content": A5_SYSTEM},
        {"role": "user", "content": a5_user},
    ], args.gen_model)
    tokens["a5"] = {"prompt": pt, "completion": ct}
    draft = raw_draft.strip()
    print(f"[zero3] A5 draft ok: {len(draft)} chars, unverified_marks={draft.count('unverified')}", flush=True)

    # ---- A2/A3 Review (draft = candidate A) ----
    review_user = (
        f"Title: {item['title']}\nTags: {item.get('tags', '')}\nQuestion body:\n{item.get('body_text', item.get('body', ''))}\n\n"
        "Candidates (anonymized; votes, time, order and length carry no meaning and must be ignored):\n\n"
        f"[Candidate A]\n{truncate(draft, 2200)}"
    )
    msgs3 = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": review_user}]
    traj3 = robust_call(gen_client, msgs3, "review", args.gen_model, tokens)
    if traj3 is None:
        print(f"[zero3] Q{qid} review unparseable, skip", flush=True)
        return False
    ex = traj3.get("examinations", {}).get("A", {})
    cr = traj3.get("critiques", {}).get("A", {})
    print(f"[zero3] review ok: A2={ex.get('code_verifiable')} A3_score={cr.get('score')}", flush=True)

    # ---- A4: Quality Gate (外部强模型 judge，论文 LLM-as-a-Judge 标准) ----
    gate_user = (
        "A1 profile: " + json.dumps(profile, ensure_ascii=False) + "\n"
        + "A2 verification of the draft: " + json.dumps(ex, ensure_ascii=False) + "\n"
        + "A3 critique of the draft: " + json.dumps(cr, ensure_ascii=False) + "\n"
        + "Draft answer:\n" + truncate(draft, 2600)
    )
    raw_gate, pt, ct, _ = chat(judge_client, [
        {"role": "system", "content": GATE_SYSTEM},
        {"role": "user", "content": gate_user},
    ], args.judge_model, max_tokens=512, use_no_think=judge_no_think)
    tokens["gate"] = {"prompt": pt, "completion": ct}
    gate = extract_json(raw_gate)
    if gate is None:
        gate = {"raw": raw_gate[:800]}
    print(f"[zero3] gate: {json.dumps(gate, ensure_ascii=False)[:200]}", flush=True)

    # ---- Save result ----
    result = {
        "QuestionId": qid,
        "meta": {k: item[k] for k in ("title", "tags", "score", "views", "date", "answer_count", "body_text") if k in item},
        "retrieved_cases": cases,
        "a1_traj": traj1,
        "draft": draft,
        "review_traj": traj3,
        "gate": gate,
        "tokens": tokens,
        "gen_model": args.gen_model,
        "judge_model": args.judge_model,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=1)
    tp = sum(v["prompt"] for v in tokens.values())
    tc = sum(v["completion"] for v in tokens.values())
    print(f"[zero3] saved {out_path} tokens pt={tp} ct={tc}", flush=True)
    return True


def main():
    ap = argparse.ArgumentParser(description="零回答帖流水线 v3 (论文 LLM-as-a-Judge + GPT-4o)")
    ap.add_argument("--in", dest="inp", required=True, help="input question JSON")
    ap.add_argument("--out", dest="out", default="", help="output result JSON (单题模式必需)")
    ap.add_argument("--outdir", type=str, default="",
                    help="批量模式：输出目录；--in 视为 jsonl 批量文件，进程内循环（BGE 只加载一次）")
    ap.add_argument("--peak_pause", type=int, default=1,
                    help="批量模式：08:30-23:00 峰时自动暂停（仅 DeepSeek 非峰跑）")
    ap.add_argument("--judge_model", type=str, default=JUDGE_MODEL_DEFAULT,
                    help="A4 judge model: 'deepseek-flash' (default), 'qwen-max' (external baseline), or 'gpt-4o'")
    ap.add_argument("--gen_model", type=str, default=DEFAULT_MODEL,
                    help="A1/A5/A2-A3 generation model (default: deepseek-flash)")
    args = ap.parse_args()

    print(f"[zero3] judge_model={args.judge_model} gen_model={args.gen_model}", flush=True)

    # ---- API clients ----
    gen_key = load_key("DEEPSEEK_API_KEY")
    gen_client = OpenAI(api_key=gen_key, base_url=DEFAULT_BASE_URL, timeout=180, max_retries=0)

    judge_no_think = True  # DeepSeek 默认关闭 thinking
    if args.judge_model == "qwen-max":
        judge_key = load_key("DASHSCOPE_API_KEY")
        if not judge_key:
            print("[zero3] WARNING: DASHSCOPE_API_KEY not found, falling back to deepseek-flash for A4")
            args.judge_model = "deepseek-flash"
            judge_client = gen_client
        else:
            judge_client = OpenAI(api_key=judge_key, base_url=QWEN_BASE_URL,
                                  timeout=180, max_retries=0)
            judge_no_think = False  # DashScope 兼容模式不接收 DeepSeek 的 thinking 参数
    elif args.judge_model == "gpt-4o":
        judge_key = load_key("OPENAI_API_KEY")
        if not judge_key:
            print("[zero3] WARNING: OPENAI_API_KEY not found, falling back to deepseek-flash for A4")
            args.judge_model = "deepseek-flash"
            judge_client = gen_client
        else:
            judge_client = OpenAI(api_key=judge_key, timeout=180, max_retries=0)
            judge_no_think = False  # GPT-4o 不支持 thinking 参数
    else:
        judge_client = gen_client
        judge_no_think = True

    # ---- 批量模式：--in jsonl + --outdir，进程内循环（BGE 一次加载）----
    if args.outdir:
        os.makedirs(args.outdir, exist_ok=True)
        import time as _t
        rctx = init_retriever()
        print("[zero3] batch mode: retriever loaded", flush=True)
        n_ok = n_skip = n_fail = 0
        for line in open(args.inp, encoding="utf-8"):
            if not line.strip():
                continue
            it0 = json.loads(line)
            out = os.path.join(args.outdir, f"{it0['QuestionId']}.json")
            if os.path.exists(out):
                n_skip += 1
                continue
            # 峰时暂停：08:30-23:00 睡眠等待（DeepSeek 非峰计费窗口）
            while args.peak_pause:
                hhmm = int(_t.strftime("%H%M"))
                if 830 <= hhmm < 2300:
                    _t.sleep(600)
                else:
                    break
            try:
                ok = run_flow(dict(it0), args, gen_client, judge_client,
                              judge_no_think, rctx, out)
            except Exception as e:
                print(f"[zero3] Q{it0.get('QuestionId')} ERROR: {e}", flush=True)
                ok = False
            n_ok += int(bool(ok))
            n_fail += int(not ok)
        print(f"[zero3] batch done: ok={n_ok} skip={n_skip} fail={n_fail}", flush=True)
        return

    # ---- 单题模式（原行为）----
    if not args.out:
        ap.error("--out is required in single-question mode")
    item = json.loads(open(args.inp, encoding="utf-8").readline())
    run_flow(item, args, gen_client, judge_client, judge_no_think,
             init_retriever(), args.out)


if __name__ == "__main__":
    from openai import OpenAI
    main()
