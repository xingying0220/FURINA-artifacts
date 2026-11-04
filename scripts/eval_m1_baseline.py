#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""M1 (Qwen3.8-27B) 零样本基线评测
- 加载本地 Qwen3.8-27B (mxfp4 量化，单卡)
- 用教师同款 SYSTEM_PROMPT 跑 A1->A4 一次性生成
- 从 val_payloads.jsonl 随机抽 N 题，计算 top1 准确率
- 断点续跑：已写入结果的 qid 跳过
"""
import os, sys, json, random, argparse, time
from vllm import LLM, SamplingParams

MODEL_PATH = "/root/autodl-tmp/models/Qwen3.8-27B"
VAL_PAYLOADS = "/root/autodl-tmp/val_payloads.jsonl"
OUT_FILE = "/root/autodl-tmp/m1_baseline_results.jsonl"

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


def load_payloads(path, n, seed):
    items = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            items.append(json.loads(line))
    rng = random.Random(seed)
    rng.shuffle(items)
    return items[:n]


def done_qids(path):
    ok = set()
    if not os.path.exists(path):
        return ok
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                rec = json.loads(line)
                if rec.get("status") == "ok":
                    ok.add(rec["QuestionId"])
            except Exception:
                pass
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100, help="number of questions to eval")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max_model_len", type=int, default=6144)
    ap.add_argument("--gpu_mem", type=float, default=0.95)
    args = ap.parse_args()

    print(f"[m1] loading payloads (n={args.n}, seed={args.seed})", flush=True)
    items = load_payloads(VAL_PAYLOADS, args.n, args.seed)
    done = done_qids(OUT_FILE)
    todo = [it for it in items if it["QuestionId"] not in done]
    print(f"[m1] total={len(items)} done={len(done)} todo={len(todo)}", flush=True)

    if not todo:
        print("[m1] nothing to do", flush=True)
    else:
        print(f"[m1] loading vLLM model {MODEL_PATH}", flush=True)
        t0 = time.time()
        llm = LLM(
            model=MODEL_PATH,
            quantization="mxfp4",
            quantization_config={"ignore": ["visual*", "*vision*"]},
            tensor_parallel_size=1,
            gpu_memory_utilization=args.gpu_mem,
            max_model_len=args.max_model_len,
            enforce_eager=True,
            trust_remote_code=True,
        )
        print(f"[m1] model loaded in {time.time()-t0:.1f}s", flush=True)

        # 构造 chat prompt，过滤超长
        tok = llm.get_tokenizer()
        max_input = args.max_model_len - 2048 - 64
        prompts = []
        valid_todo = []
        skipped = 0
        for it in todo:
            msgs = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": it["user"]},
            ]
            try:
                prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            except Exception:
                prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            n_tok = len(tok.encode(prompt))
            if n_tok > max_input:
                skipped += 1
                continue
            prompts.append(prompt)
            valid_todo.append(it)
        print(f"[m1] prompts: valid={len(prompts)} skipped_too_long={skipped} (max_input={max_input})", flush=True)

        sp = SamplingParams(temperature=0, max_tokens=2048)
        print(f"[m1] generating {len(prompts)} outputs...", flush=True)
        t0 = time.time()
        outputs = llm.generate(prompts, sp)
        print(f"[m1] generation done in {time.time()-t0:.1f}s", flush=True)

        with open(OUT_FILE, "a", encoding="utf-8") as f:
            for it, out in zip(valid_todo, outputs):
                text = out.outputs[0].text
                traj = extract_json(text)
                ranking = (traj or {}).get("ranking") or []
                top = ranking[0].get("candidate") if ranking else None
                gold = it["gold_letter"]
                correct = (top == gold)
                rec = {
                    "status": "ok",
                    "QuestionId": it["QuestionId"],
                    "gold_letter": gold,
                    "m1_top_letter": top,
                    "correct": correct,
                    "disputed": bool((traj or {}).get("disputed")),
                    "finish_reason": out.outputs[0].finish_reason,
                    "out_len": len(text),
                    "out_preview": text[:300],
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"[m1] results appended to {OUT_FILE}", flush=True)

    # 统计
    recs = []
    with open(OUT_FILE, encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
                if r.get("status") == "ok" and r["QuestionId"] in {it["QuestionId"] for it in items}:
                    recs.append(r)
            except Exception:
                pass
    if recs:
        acc = sum(1 for r in recs if r["correct"]) / len(recs)
        disp = sum(1 for r in recs if r.get("disputed")) / len(recs)
        print(f"[m1] ===== RESULT =====", flush=True)
        print(f"[m1] n={len(recs)} top1_acc={acc:.4f} disputed_rate={disp:.4f}", flush=True)
    else:
        print("[m1] no results to summarize", flush=True)


if __name__ == "__main__":
    main()
