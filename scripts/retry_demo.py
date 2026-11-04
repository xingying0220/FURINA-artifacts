#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""重试 Q79796450（带 repair），并打印 Q79188565 完整轨迹"""
import json, time
from openai import OpenAI

MODEL = "deepseek-flash"
BASE_URL = "https://api.deepseek.com"
ENV_FILE = "/root/autodl-tmp/.env"
NO_THINK = {"thinking": {"type": "disabled"}}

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

REPAIR_PROMPT = (
    "Your previous JSON was incomplete or invalid. Re-output the SAME result as ONE compact JSON object following the "
    "schema: drop redundant wording, at most 2 issues per candidate, evidence <=10 words, no prose, no fences."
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


def chat(client, messages, tries=5):
    delay = 2.0
    last = None
    for i in range(tries):
        try:
            r = client.chat.completions.create(
                model=MODEL, messages=messages, temperature=0, max_tokens=6144, extra_body=NO_THINK)
            c = r.choices[0]
            return c.message.content, c.finish_reason
        except Exception as e:
            last = e
            time.sleep(delay)
            delay = min(delay * 2, 60.0)
    raise last


client = OpenAI(api_key=load_key(), base_url=BASE_URL, timeout=120, max_retries=0)

print("===== Q79188565 full record =====")
for line in open("/root/autodl-tmp/demo_trajectories.jsonl", encoding="utf-8"):
    r = json.loads(line)
    if r["QuestionId"] == 79188565:
        print(json.dumps(r["trajectory"], ensure_ascii=False, indent=1))

print("\n===== retry Q79796450 =====")
for line in open("/root/autodl-tmp/demo_payloads.jsonl", encoding="utf-8"):
    item = json.loads(line)
    if item["QuestionId"] == 79796450:
        break
messages = [
    {"role": "system", "content": SYSTEM_PROMPT},
    {"role": "user", "content": item["user"]},
]
raw, finish = chat(client, messages)
traj = extract_json(raw)
if traj is None:
    messages += [
        {"role": "assistant", "content": raw if finish != "length" else raw[:3000]},
        {"role": "user", "content": REPAIR_PROMPT},
    ]
    raw2, finish2 = chat(client, messages)
    traj = extract_json(raw2)
if traj is None:
    print("STILL FAIL")
    print(raw[-500:])
else:
    rec = {"status": "ok", "QuestionId": 79796450, "candidate_map": item["cand_map"],
           "teacher_top": (traj.get("ranking") or [{}])[0].get("candidate"), "trajectory": traj}
    with open("/root/autodl-tmp/demo_trajectories.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(json.dumps(traj, ensure_ascii=False, indent=1))
