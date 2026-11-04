#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""API 旗舰基线：DeepSeek-V4-Pro 在 TEST 集上的排序
- zs  ：非思考模式，直接输出 p_best 排序 JSON
- cot ：思考模式（reasoning_content），最终输出排序 JSON
- 流式读 payload，有界并发（2GB 内存约束）；按 (qid, mode) 断点续跑
"""
import os, json, time, argparse
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from openai import OpenAI

MODEL = "deepseek-v4-pro"
BASE_URL = "https://api.deepseek.com"
ENV_FILE = "/root/autodl-tmp/.env"
PAYLOADS = "/root/autodl-tmp/test_payloads.jsonl"
OUT_FILE = "/root/autodl-tmp/flagship_baseline.jsonl"
MAX_TOKENS_ZS = 1024
MAX_TOKENS_COT = 16384

BASE_INSTRUCTION = (
    "You are a Stack Overflow answer arbiter. Rank the anonymized candidates by p_best, values summing to 1.0. "
    "Votes, posting time, candidate order and answer length are NOT evidence; do not invent APIs. "
    "Return exactly one compact JSON object, no fences, no extra text: "
    '{"ranking": [{"candidate": "X", "p_best": 0.0, "reason": "<=12 words"}]}'
)
ZS_INSTRUCTION = BASE_INSTRUCTION
COT_INSTRUCTION = (
    "You are a Stack Overflow answer arbiter. Carefully reason through each candidate's correctness, version "
    "consistency and completeness, then rank the anonymized candidates by p_best summing to 1.0. "
    "Votes, posting time, order and length are NOT evidence. Put your reasoning in the thinking channel; return as the "
    "final message exactly one compact JSON object, no fences: "
    '{"ranking": [{"candidate": "X", "p_best": 0.0, "reason": "<=12 words"}]}'
)
REPAIR_PROMPT = (
    "Re-output ONLY the compact JSON {\"ranking\":[...]} for the same result, no prose, no fences."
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

def chat(client, messages, mode, tries=6):
    max_tokens = MAX_TOKENS_COT if mode == "cot" else MAX_TOKENS_ZS
    extra = {"thinking": {"type": "enabled" if mode == "cot" else "disabled"}}
    delay = 2.0
    last = None
    for i in range(tries):
        try:
            kwargs = dict(model=MODEL, messages=messages, max_tokens=max_tokens, extra_body=extra)
            if mode == "zs":
                kwargs["temperature"] = 0  # thinking 模式不支持 temperature
            r = client.chat.completions.create(**kwargs)
            c = r.choices[0]
            return c.message.content, r.usage.prompt_tokens, r.usage.completion_tokens, c.finish_reason
        except Exception as e:
            last = e
            if "402" in str(e):
                raise  # balance exhausted: do not pointlessly retry
            if i == tries - 1:
                break
            time.sleep(delay)
            delay = min(delay * 2, 60.0)
    raise last

def gen_mode(client, item, mode):
    instr = COT_INSTRUCTION if mode == "cot" else ZS_INSTRUCTION
    messages = [
        {"role": "system", "content": instr},
        {"role": "user", "content": item["user"]},
    ]
    raw, pt, ct, finish = chat(client, messages, mode)
    obj = extract_json(raw)
    if obj is None:
        messages += [
            {"role": "assistant", "content": raw if finish != "length" else raw[:2000]},
            {"role": "user", "content": REPAIR_PROMPT},
        ]
        raw2, pt2, ct2, _ = chat(client, messages, mode, tries=3)
        obj = extract_json(raw2)
        pt += pt2
        ct += ct2
    if obj is None or not obj.get("ranking"):
        raise ValueError(f"no ranking JSON after repair (finish={finish})")
    ranking = obj["ranking"]
    top = ranking[0].get("candidate")
    return {
        "status": "ok",
        "mode": mode,
        "model": MODEL,
        "QuestionId": item["QuestionId"],
        "candidate_map": item["cand_map"],
        "gold_letter": item["gold_letter"],
        "top_letter": top,
        "gold_agreement": top == item["gold_letter"],
        "ranking": [{"candidate": x.get("candidate"), "p_best": x.get("p_best")} for x in ranking],
        "tokens": {"prompt": pt, "completion": ct},
    }

def done_pairs(path):
    ok = set()
    if not os.path.exists(path):
        return ok
    for line in open(path, encoding="utf-8"):
        try:
            r = json.loads(line)
            if r.get("status") == "ok":
                ok.add((int(r["QuestionId"]), r["mode"]))
        except Exception:
            pass
    return ok

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--modes", default="zs,cot")
    ap.add_argument("--qids-file", default=None, help="only process QuestionIds listed in this file")
    args = ap.parse_args()
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]

    qid_filter = None
    if args.qids_file:
        qid_filter = set()
        with open(args.qids_file, encoding="utf-8") as qf:
            for line in qf:
                line = line.strip()
                if line:
                    qid_filter.add(int(line))

    client = OpenAI(api_key=load_key(), base_url=BASE_URL, timeout=180, max_retries=0)
    skip = done_pairs(OUT_FILE)

    total = 0
    todo_n = 0
    with open(PAYLOADS, encoding="utf-8") as f:
        for line in f:
            total += 1
            qid = int(json.loads(line)["QuestionId"])
            if qid_filter is not None and qid not in qid_filter:
                continue
            todo_n += sum(1 for m in modes if (qid, m) not in skip)
    print(f"[flagship] payload={total} todo_calls={todo_n} modes={modes} workers={args.workers}", flush=True)

    state = {"done": 0, "agree": 0, "pt": 0, "ct": 0, "fail": 0}
    t0 = time.time()
    max_inflight = args.workers * 2

    with open(OUT_FILE, "a", encoding="utf-8") as out_f:
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            inflight = set()

            def drain(block):
                if not inflight:
                    return
                done, _ = wait(inflight, timeout=None if block else 0, return_when=FIRST_COMPLETED)
                for fut in done:
                    inflight.discard(fut)
                    key = fut._key
                    try:
                        rec = fut.result()
                        out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        state["done"] += 1
                        state["agree"] += int(rec["gold_agreement"])
                        state["pt"] += rec["tokens"]["prompt"]
                        state["ct"] += rec["tokens"]["completion"]
                    except Exception as e:
                        out_f.write(json.dumps({"status": "error", "QuestionId": key[0], "mode": key[1],
                                               "error": f"{type(e).__name__}: {e}"}, ensure_ascii=False) + "\n")
                        state["fail"] += 1
                    out_f.flush()
                    n = state["done"] + state["fail"]
                    if n % 25 == 0:
                        print(f"[flagship] {n}/{todo_n} ok={state['done']} fail={state['fail']} "
                              f"gold_agree={state['agree']/max(state['done'],1):.3f} "
                              f"pt={state['pt']} ct={state['ct']} "
                              f"elapsed={(time.time()-t0)/60:.1f}min", flush=True)

            with open(PAYLOADS, encoding="utf-8") as f:
                for line in f:
                    item = json.loads(line)
                    qid = int(item["QuestionId"])
                    if qid_filter is not None and qid not in qid_filter:
                        continue
                    for m in modes:
                        if (qid, m) in skip:
                            continue
                        while len(inflight) >= max_inflight:
                            drain(True)
                        fut = ex.submit(gen_mode, client, item, m)
                        fut._key = (qid, m)
                        inflight.add(fut)
            while inflight:
                drain(True)

    print(f"[flagship] FINISHED ok={state['done']} fail={state['fail']} "
          f"gold_agreement={state['agree']/max(state['done'],1):.4f} "
          f"tokens pt={state['pt']} ct={state['ct']} -> {OUT_FILE}", flush=True)

if __name__ == "__main__":
    main()
