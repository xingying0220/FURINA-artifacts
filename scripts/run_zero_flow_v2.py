#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""零回答帖完整演示流 v2（含真实检索注入）：A1画像(无案例) -> BGE-M3检索top3
-> A5起草(带案例) -> A2/A3审查 -> A4质量闸门。与 v1 唯一区别：{top3_cases} 真实注入。"""
import os, json, time, argparse
os.environ.setdefault("SENTENCE_TRANSFORMERS_HOME", "/root/autodl-tmp/hf_cache")
from openai import OpenAI

MODEL = "deepseek-flash"
BASE_URL = "https://api.deepseek.com"
ENV_FILE = "/root/autodl-tmp/.env"
MAX_TOKENS = 6144
NO_THINK = {"thinking": {"type": "disabled"}}
BGE_MODEL = "/root/autodl-tmp/models/bge-m3"
FAISS_PATH = "/root/autodl-tmp/faiss_index/bge_m3_train.faiss"
META_PATH = "/root/autodl-tmp/faiss_index/question_meta.parquet"
PAIRS = "/root/autodl-tmp/multi_splits/multi_train_pairs.parquet"
SIM_MIN = 0.6
TOPK = 3
CASE_CHARS = 700

SYSTEM_PROMPT = (
    "You are a Stack Overflow answer arbitration engine impersonating four sequential roles. "
    "Be extremely terse; this is machine-reading data, not prose.\n"
    "A1 Profiler: intent, explicit/strongly-implied version constraints, success criteria, possible X-Y problem; "
    "all grounded in the question; one quoted evidence <=15 words.\n"
    "A2 Examiner per candidate: code_verifiable = pass / fail / unverifiable; at most 2 issues, each <=12 words with a "
    "short quoted snippet; version_consistency <=10 words.\n"
    "A3 Devil's Advocate per candidate: scores A timeliness, B generality, C depth/WHY, D completeness/failure modes, "
    "E alternatives, F sycophancy as integers 1-5. Give evidence only for scores other than 3, each <=10 words; "
    "no evidence means the score must be 3. top_concern <=15 words.\n"
    "A4 Arbiter: rank by p_best summing to 1.0 using only the three reports; reason <=12 words each. "
    "disputed=true iff top two p_best differ by <0.15.\n"
    "HARD RULES: votes, posting time, order and length are never evidence; do not invent APIs. "
    "Return exactly one compact JSON object, no fences, no extra text. Schema:\n"
    '{"profile": {"intent_type": "bug_fix|how_to|conceptual|code_review|other", "version_constraints": [], '
    '"success_criteria": "...", "xy_problem_suspected": false, "evidence": "...", "confidence": "high|medium|low"}, '
    '"examinations": {"X": {"code_verifiable": "pass|fail|unverifiable", "issues": [], "version_consistency": ""}}, '
    '"critiques": {"X": {"scores": {"A": 1, "B": 1, "C": 1, "D": 1, "E": 1, "F": 1}, "evidence": {"A": ""}, '
    '"top_concern": ""}}, '
    '"ranking": [{"candidate": "X", "p_best": 0.0, "reason": ""}], '
    '"disputed": false, "dispute_reason": ""}'
)

A5_SYSTEM = (
    'You are a senior Stack Overflow answerer. You write complete, self-contained answers for questions that have '
    'no answer yet. You ground every API call, flag, and parameter in the retrieved solved cases; when the cases do '
    'not cover something, you mark it "unverified" instead of inventing it. You never ask for more information and '
    'never refuse to answer.'
)
A5_USER = """Write the final answer for the question below, as Markdown (no JSON, no meta-commentary about being an AI). This draft goes through a single A2/A3 review and a single A4 gate — there is no revision round and no external escalation, so it must be correct and complete on the first pass.

Structure (in this order):
1. **What is happening** — 1-3 sentences diagnosing the root cause, consistent with A1's profile.
2. **Fix** — the complete code in ONE fenced block. Every API, parameter, and version-sensitive detail MUST match how it is used in the retrieved cases; if a detail is not covered by any case, append the comment `# unverified: <why>` on that line.
3. **Why it works** — 2-4 sentences.

Hard rules:
1. NEVER invent APIs, flags, parameters, or package names. If the cases don't show it, mark "unverified" — never guess.
2. NEVER fabricate error messages, benchmarks, or "I tested this" claims.
3. Follow A1's version constraints exactly (e.g. pandas 1.5.3 -> no pandas-2.0-only APIs).
4. If the question is underspecified, answer the most probable interpretation recorded in A1's profile, and open the answer with one line: "Assuming <interpretation>."
5. A reader with only this answer must be able to apply the fix (imports included).
6. If evidence is thin, still answer — with more "unverified" marks, not fewer words.

Question title: {title}
Question body: {question_body}
A1 profile: {a1_profile}
Retrieved solved cases (top-3, training-set index): {top3_cases}"""

GATE_SYSTEM = (
    "You are the single-round quality gate for a generated answer to a zero-answer question. Rule ONLY on the "
    "reports and the draft provided. Be terse; this is machine-reading data. Return exactly one compact JSON object, "
    "no fences, no extra text. Schema:\n"
    '{"score": 7, "pass": true, "blockers": [], "reason": "<=20 words"}\n'
    'score = absolute answer quality 1-10; "pass" must be false when score<6 or when A2 code_verifiable is "fail"; '
    "blockers: at most 3 items, each <=12 words, empty if pass."
)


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


def truncate(s, n):
    return s if len(s) <= n else s[:n] + f"\n...[truncated, {len(s)-n} more chars]"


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
    raw, pt, ct, finish = chat(client, messages)
    data = extract_json(raw)
    if data is None:
        messages = messages + [
            {"role": "assistant", "content": raw if finish != "length" else raw[:3000]},
            {"role": "user", "content": "Your previous JSON was incomplete or invalid. Re-output the SAME result as ONE compact JSON object following the schema; no prose, no fences."},
        ]
        raw2, pt2, ct2, _ = chat(client, messages, max_tokens=6144, tries=3)
        data = extract_json(raw2)
        pt += pt2
        ct += ct2
    tokens[tag] = {"prompt": pt, "completion": ct}
    return data


def html_to_text(raw):
    import re, html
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


def retrieve_cases(item):
    import faiss, numpy as np, pandas as pd
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(BGE_MODEL, device="cpu")
    index = faiss.read_index(FAISS_PATH)
    meta = pd.read_parquet(META_PATH)
    q = item["title"] + " " + item["tags"]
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
    # fetch accepted answers from train pairs
    cases = []
    if hits:
        df = pd.read_parquet(PAIRS, columns=["QuestionId", "AnswerId", "AnswerBody", "AcceptedAnswerId", "Title"])
        for qid, sim in hits:
            g = df[df["QuestionId"] == qid]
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", dest="out", required=True)
    args = ap.parse_args()

    item = json.loads(open(args.inp, encoding="utf-8").readline())
    qid = item["QuestionId"]
    print(f"[zero2] Q{qid} title={item['title'][:60]}", flush=True)

    client = OpenAI(api_key=load_key(), base_url=BASE_URL, timeout=180, max_retries=0)
    tokens = {}

    # ---- A1 (never gets retrieval cases, per shared_context_block spec) ----
    msgs1 = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": item["user"]}]
    traj1 = robust_call(client, msgs1, "a1", tokens)
    if traj1 is None:
        raise SystemExit("A1 JSON unparseable")
    profile = traj1.get("profile", {})
    print(f"[zero2] A1 ok: intent={profile.get('intent_type')} conf={profile.get('confidence')}", flush=True)

    # ---- real retrieval (BGE-M3 + FAISS, sim>=0.6, top-3) ----
    cases = retrieve_cases(item)
    for c in cases:
        print(f"[zero2] case: Q{c['qid']} sim={c['sim']} {c['title'][:50]}", flush=True)

    # ---- A5 draft grounded in retrieved cases ----
    a5_user = A5_USER.format(
        title=item["title"],
        question_body=item["body_text"],
        a1_profile=json.dumps(profile, ensure_ascii=False),
        top3_cases=format_cases(cases),
    )
    raw_draft, pt, ct, _ = chat(client, [
        {"role": "system", "content": A5_SYSTEM},
        {"role": "user", "content": a5_user},
    ])
    tokens["a5"] = {"prompt": pt, "completion": ct}
    draft = raw_draft.strip()
    print(f"[zero2] A5 draft ok: {len(draft)} chars, unverified_marks={draft.count('unverified')}", flush=True)

    # ---- A2/A3 review (deployed arbitration prompt, draft = candidate A) ----
    review_user = (
        f"Title: {item['title']}\nTags: {item['tags']}\nQuestion body:\n{item['body_text']}\n\n"
        "Candidates (anonymized; votes, time, order and length carry no meaning and must be ignored):\n\n"
        f"[Candidate A]\n{truncate(draft, 2200)}"
    )
    msgs3 = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": review_user}]
    traj3 = robust_call(client, msgs3, "review", tokens)
    if traj3 is None:
        raise SystemExit("review JSON unparseable")
    ex = traj3.get("examinations", {}).get("A", {})
    cr = traj3.get("critiques", {}).get("A", {})
    print(f"[zero2] review ok: A2={ex.get('code_verifiable')} A3_scores={cr.get('scores')}", flush=True)

    # ---- A4 gate ----
    gate_user = (
        "A1 profile: " + json.dumps(profile, ensure_ascii=False) + "\n"
        + "A2 verification of the draft: " + json.dumps(ex, ensure_ascii=False) + "\n"
        + "A3 critique of the draft: " + json.dumps(cr, ensure_ascii=False) + "\n"
        + "Draft answer:\n" + truncate(draft, 2600)
    )
    raw_gate, pt, ct, _ = chat(client, [
        {"role": "system", "content": GATE_SYSTEM},
        {"role": "user", "content": gate_user},
    ], max_tokens=512)
    tokens["gate"] = {"prompt": pt, "completion": ct}
    gate = extract_json(raw_gate)
    if gate is None:
        gate = {"raw": raw_gate[:800]}
    print(f"[zero2] gate: {json.dumps(gate, ensure_ascii=False)[:200]}", flush=True)

    result = {
        "QuestionId": qid,
        "meta": {k: item[k] for k in ("title", "tags", "score", "views", "date", "answer_count", "body_text")},
        "retrieved_cases": cases,
        "a1_traj": traj1,
        "draft": draft,
        "review_traj": traj3,
        "gate": gate,
        "tokens": tokens,
        "model": MODEL,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=1)
    tp = sum(v["prompt"] for v in tokens.values())
    tc = sum(v["completion"] for v in tokens.values())
    print(f"[zero2] saved {args.out} tokens pt={tp} ct={tc}", flush=True)


if __name__ == "__main__":
    main()
