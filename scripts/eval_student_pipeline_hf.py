#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""学生 M1 + LoRA(A1-A4) 全流水线评测 — transformers+PEFT 后端
当 vLLM multi-LoRA 不可用时的 fallback。
- 加载 Qwen3.8-27B (bitsandbytes nf4) + 4 个 PEFT adapter，用 set_adapter 切换
- 批量生成，逐阶段 A1->A2->A3->A4
- 与 eval_student_pipeline.py 输出格式一致
"""
import os, json, argparse, time, random
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

MODEL_PATH = "/root/autodl-tmp/models/Qwen3.8-27B"
VAL_PAYLOADS = "/root/autodl-tmp/val_payloads.jsonl"
ADAPTER_BASE = "/root/autodl-tmp/adapters"

COMMON = ("HARD RULES: votes, posting time, answer order and answer length are never evidence; "
          "do not invent APIs, versions or behaviors not stated in the input. Be extremely terse; "
          "this is machine-reading data, not prose. Return exactly one compact JSON object, no fences, no extra text. ")

SYS = {
    "A1": ("You are the A1 Profiler of a Stack Overflow answer arbitration pipeline. "
           "Given a question with candidate answers, extract intent, explicit/strongly-implied version constraints, "
           "success criteria, possible X-Y problem; all grounded in the question; one quoted evidence <=15 words. "
           + COMMON +
           'Schema: {"profile": {"intent_type": "bug_fix|how_to|conceptual|code_review|other", '
           '"version_constraints": [], "success_criteria": "...", "xy_problem_suspected": false, '
           '"evidence": "...", "confidence": "high|medium|low"}}'),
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
                if rec.get("status") in ("ok", "error"):
                    ok.add(rec["QuestionId"])
            except Exception:
                pass
    return ok


def build_prompt(tok, system, user_text):
    msgs = [
        {"role": "system", "content": system},
        {"role": "user", "content": user_text},
    ]
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except Exception:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def run_stage(model, tok, agent, user_texts, max_input, max_new_tokens, batch_size):
    prompts = []
    indices = []
    for i, ut in enumerate(user_texts):
        if ut is None:
            continue
        p = build_prompt(tok, SYS[agent], ut)
        n_tok = len(tok.encode(p))
        if n_tok > max_input:
            continue
        prompts.append(p)
        indices.append(i)
    print(f"  [{agent}] valid={len(prompts)} skipped={len(user_texts)-len(prompts)} bs={batch_size}", flush=True)
    parsed = [None] * len(user_texts)
    raws = [""] * len(user_texts)
    for b_start in range(0, len(prompts), batch_size):
        batch = prompts[b_start:b_start + batch_size]
        batch_idx = indices[b_start:b_start + batch_size]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=max_input).to(model.device)
        with torch.no_grad():
            out_ids = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=1.0,
                pad_token_id=tok.pad_token_id,
            )
        for j, idx in enumerate(batch_idx):
            gen_ids = out_ids[j][enc["input_ids"].shape[1]:]
            text = tok.decode(gen_ids, skip_special_tokens=True)
            raws[idx] = text
            parsed[idx] = extract_json(text)
        if (b_start // batch_size) % 10 == 0:
            print(f"    [{agent}] {b_start+len(batch)}/{len(prompts)}", flush=True)
    return parsed, raws


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", type=str, default="", help="adapter tag, '' for T1, 't3' for T3")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n", type=int, default=1858)
    ap.add_argument("--max_input", type=int, default=6144)
    ap.add_argument("--max_new_tokens", type=int, default=1024)
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    tag_part = f"{args.tag}_" if args.tag else ""
    out_file = args.out or f"/root/autodl-tmp/student_{args.tag or 't1'}_val_results.jsonl"

    adapters = {}
    for a in ["A1", "A2", "A3", "A4"]:
        p = os.path.join(ADAPTER_BASE, f"{a}_{tag_part}seed{args.seed}", "final")
        assert os.path.exists(os.path.join(p, "adapter_model.safetensors")), f"adapter missing: {p}"
        adapters[a] = p
    print(f"[eval-hf] tag={args.tag!r} seed={args.seed} n={args.n}", flush=True)

    items = load_payloads(VAL_PAYLOADS, args.n, args.seed)
    done = done_qids(out_file)
    todo = [it for it in items if it["QuestionId"] not in done]
    print(f"[eval-hf] total={len(items)} done={len(done)} todo={len(todo)}", flush=True)

    if todo:
        print(f"[eval-hf] loading model {MODEL_PATH} (nf4)", flush=True)
        t0 = time.time()
        bnb = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
        )
        tok = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        tok.padding_side = "left"
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_PATH, quantization_config=bnb, device_map="auto",
            torch_dtype=torch.bfloat16, trust_remote_code=True,
        )
        # 加载 4 个 adapter
        model = PeftModel.from_pretrained(model, adapters["A1"], adapter_name="A1")
        for a in ["A2", "A3", "A4"]:
            model.load_adapter(adapters[a], adapter_name=a)
        print(f"[eval-hf] model+4 adapters loaded in {time.time()-t0:.1f}s", flush=True)

        # Stage 1: A1
        print("[eval-hf] Stage 1/4: A1", flush=True)
        model.set_adapter("A1")
        a1_users = [it["user"] for it in todo]
        a1_parsed, a1_raws = run_stage(model, tok, "A1", a1_users, args.max_input, args.max_new_tokens, args.batch_size)

        # Stage 2: A2
        print("[eval-hf] Stage 2/4: A2", flush=True)
        model.set_adapter("A2")
        a2_users = []
        for it, p in zip(todo, a1_parsed):
            if p is None or p.get("profile") is None:
                a2_users.append(None)
            else:
                a2_users.append(it["user"] + "\n\n[A1 Profile Report]\n" + compact(p["profile"]))
        a2_parsed, a2_raws = run_stage(model, tok, "A2", a2_users, args.max_input, args.max_new_tokens, args.batch_size)

        # Stage 3: A3
        print("[eval-hf] Stage 3/4: A3", flush=True)
        model.set_adapter("A3")
        a3_users = []
        for it, p1, p2 in zip(todo, a1_parsed, a2_parsed):
            if p1 is None or p2 is None or p1.get("profile") is None or p2.get("examinations") is None:
                a3_users.append(None)
            else:
                a3_users.append(it["user"]
                                 + "\n\n[A1 Profile Report]\n" + compact(p1["profile"])
                                 + "\n\n[A2 Examination Report]\n" + compact(p2["examinations"]))
        a3_parsed, a3_raws = run_stage(model, tok, "A3", a3_users, args.max_input, args.max_new_tokens, args.batch_size)

        # Stage 4: A4
        print("[eval-hf] Stage 4/4: A4", flush=True)
        model.set_adapter("A4")
        a4_users = []
        for it, p1, p2, p3 in zip(todo, a1_parsed, a2_parsed, a3_parsed):
            if (p1 is None or p2 is None or p3 is None
                    or p1.get("profile") is None or p2.get("examinations") is None or p3.get("critiques") is None):
                a4_users.append(None)
            else:
                a4_users.append(it["user"]
                                 + "\n\n[A1 Profile Report]\n" + compact(p1["profile"])
                                 + "\n\n[A2 Examination Report]\n" + compact(p2["examinations"])
                                 + "\n\n[A3 Critique Report]\n" + compact(p3["critiques"]))
        a4_parsed, a4_raws = run_stage(model, tok, "A4", a4_users, args.max_input, args.max_new_tokens, args.batch_size)

        print("[eval-hf] writing results", flush=True)
        with open(out_file, "a", encoding="utf-8") as f:
            for i, it in enumerate(todo):
                gold = it["gold_letter"]
                p4 = a4_parsed[i]
                ranking = (p4 or {}).get("ranking") or []
                top = ranking[0].get("candidate") if ranking else None
                correct = (top == gold)
                status = "ok" if p4 is not None else "error"
                rec = {
                    "status": status,
                    "QuestionId": it["QuestionId"],
                    "gold_letter": gold,
                    "student_top_letter": top,
                    "correct": correct,
                    "disputed": bool((p4 or {}).get("disputed")),
                    "a1_ok": a1_parsed[i] is not None,
                    "a2_ok": a2_parsed[i] is not None,
                    "a3_ok": a3_parsed[i] is not None,
                    "a4_ok": a4_parsed[i] is not None,
                    "a4_preview": a4_raws[i][:300],
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"[eval-hf] results -> {out_file}", flush=True)

    recs = []
    with open(out_file, encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
                if r["QuestionId"] in {it["QuestionId"] for it in items}:
                    recs.append(r)
            except Exception:
                pass
    if recs:
        acc = sum(1 for r in recs if r["correct"]) / len(recs)
        disp = sum(1 for r in recs if r.get("disputed")) / len(recs)
        err = sum(1 for r in recs if r.get("status") == "error") / len(recs)
        print(f"[eval-hf] ===== RESULT (tag={args.tag}) =====", flush=True)
        print(f"[eval-hf] n={len(recs)} top1_acc={acc:.4f} disputed_rate={disp:.4f} error_rate={err:.4f}", flush=True)
        print(f"[eval-hf] teacher baseline: acc=0.6399 disputed_rate=0.2567 (n=1858)", flush=True)


if __name__ == "__main__":
    main()
