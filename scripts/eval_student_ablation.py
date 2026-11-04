#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""学生模型按消融变体评测

加载变体专属 adapter，按变体依赖链运行 agent 序列，提取 top1 与 gold 比较。
V4（去 A4）用 A3 score 聚合替代 A4 ranking。

变体 adapter 路径：
  needs_regen 的 agent: adapters/{agent}_{variant}_{tag}_seed{N}/final/
  复用的 agent:          adapters/{agent}_{tag}_seed{N}/final/

断点续跑：已写入 ok/error 状态的 qid 跳过
"""
import os, sys, json, argparse, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ablation_config import (
    CONFIG, AGENT_KEY, compact, get_sys, get_deps, get_agents,
    get_retrieval_agents, needs_regen, get_report_from_parsed,
    build_user_text, get_adapter_paths, get_eval_out, compute_v4_ranking,
)

MODEL_PATH = "/root/autodl-tmp/models/Qwen3.8-27B"
VAL_PAYLOADS = "/root/autodl-tmp/val_payloads.jsonl"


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
    import random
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


def run_stage(llm, sp, tok, sys_prompt, lora_req, user_texts, max_input, stage_name):
    """批量跑一个 agent 阶段，返回 (parsed_objs, raw_texts)，失败为 None"""
    prompts = []
    indices = []
    for i, ut in enumerate(user_texts):
        if ut is None:
            continue
        p = build_prompt(tok, sys_prompt, ut)
        n_tok = len(tok.encode(p))
        if n_tok > max_input:
            continue
        prompts.append(p)
        indices.append(i)
    print(f"  [{stage_name}] valid={len(prompts)} skipped={len(user_texts)-len(prompts)}", flush=True)
    if not prompts:
        return [None] * len(user_texts), [""] * len(user_texts)
    outputs = llm.generate(prompts, sp, lora_request=lora_req)
    parsed = [None] * len(user_texts)
    raws = [""] * len(user_texts)
    for idx, out in zip(indices, outputs):
        text = out.outputs[0].text
        raws[idx] = text
        parsed[idx] = extract_json(text)
    return parsed, raws


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=list(CONFIG.keys()),
                    help="消融变体: full|v1|v2|v3|v4")
    ap.add_argument("--tag", type=str, default="t3",
                    help="adapter tag（t3 或空串）")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n", type=int, default=1858, help="number of val questions")
    ap.add_argument("--max_model_len", type=int, default=8192)
    ap.add_argument("--max_tokens", type=int, default=1024)
    ap.add_argument("--gpu_mem", type=float, default=0.90)
    ap.add_argument("--out", type=str, default=None)
    ap.add_argument("--use_retrieval", action="store_true", default=True,
                    help="启用 BGE-M3+FAISS 检索注入到 A2/A3/A4（默认 True）")
    ap.add_argument("--no_retrieval", dest="use_retrieval", action="store_false",
                    help="不启用检索")
    args = ap.parse_args()

    variant = args.variant
    active_agents = get_agents(variant)
    retrieval_agents = get_retrieval_agents(variant)

    out_file = args.out or get_eval_out(variant, args.tag, args.use_retrieval)
    adapters = get_adapter_paths(variant, args.tag, args.seed)

    # 校验 adapter 存在（V4 没有 A4 adapter）
    for agent, path in adapters.items():
        safetensors = os.path.join(path, "adapter_model.safetensors")
        assert os.path.exists(safetensors), f"adapter missing: {safetensors}"

    print(f"[eval] variant={variant} tag={args.tag!r} seed={args.seed} n={args.n}", flush=True)
    print(f"[eval] use_retrieval={args.use_retrieval} active_agents={active_agents}", flush=True)
    print(f"[eval] adapters: {adapters}", flush=True)
    print(f"[eval] out_file: {out_file}", flush=True)

    items = load_payloads(VAL_PAYLOADS, args.n, args.seed)
    done = done_qids(out_file)
    todo = [it for it in items if it["QuestionId"] not in done]
    print(f"[eval] total={len(items)} done={len(done)} todo={len(todo)}", flush=True)

    if not todo:
        print("[eval] nothing to do", flush=True)
        return

    # 加载 vLLM
    n_loras = len(active_agents)
    print(f"[eval] loading vLLM model {MODEL_PATH} with {n_loras} LoRAs", flush=True)
    t0 = time.time()
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    llm = LLM(
        model=MODEL_PATH,
        quantization="mxfp4",
        quantization_config={"ignore": ["visual*", "*vision*"]},
        tensor_parallel_size=1,
        gpu_memory_utilization=args.gpu_mem,
        max_model_len=args.max_model_len,
        enforce_eager=True,
        trust_remote_code=True,
        enable_lora=True,
        max_loras=n_loras,
        max_lora_rank=32,
    )
    print(f"[eval] model loaded in {time.time()-t0:.1f}s", flush=True)

    tok = llm.get_tokenizer()
    max_input = args.max_model_len - args.max_tokens - 64
    sp = SamplingParams(temperature=0, max_tokens=args.max_tokens)

    # LoRA requests（按 agent 在 active_agents 中的顺序分配 ID）
    lora_reqs = {}
    for i, agent in enumerate(active_agents):
        lora_reqs[agent] = LoRARequest(agent, i + 1, adapters[agent])

    # 检索（仅 use_retrieval 时）
    cases_per_item = None
    if args.use_retrieval:
        from retriever import Retriever, build_injection_text
        t_r0 = time.time()
        retriever = Retriever()
        cases_per_item = retriever.retrieve_batch(todo)
        n_with = sum(1 for c in cases_per_item if c)
        avg = sum(len(c) for c in cases_per_item) / len(cases_per_item)
        print(f"[eval] retrieval done in {time.time()-t_r0:.1f}s "
              f"({n_with}/{len(todo)} with >=1 case, avg={avg:.2f})", flush=True)

    # 按变体执行链运行各 agent
    parsed = {}  # agent -> list of parsed outputs
    raws = {}    # agent -> list of raw texts

    for agent in active_agents:
        deps = get_deps(variant, agent)
        sys_prompt = get_sys(variant, agent)
        print(f"[eval] Stage {active_agents.index(agent)+1}/{len(active_agents)}: {agent} "
              f"(deps={deps})", flush=True)

        # 为每题构建 user_text
        user_texts = []
        for i, it in enumerate(todo):
            # 从已完成的 deps 提取报告
            reports = {}
            all_deps_ok = True
            for dep in deps:
                dep_parsed = parsed.get(dep, [None] * len(todo))[i] if dep in parsed else None
                rep = get_report_from_parsed(dep, dep_parsed)
                if rep is None:
                    all_deps_ok = False
                    break
                reports[dep] = rep

            if not all_deps_ok:
                user_texts.append(None)
                continue

            # cases_text（仅当 agent 接检索时）
            ct = ""
            if args.use_retrieval and agent in retrieval_agents and cases_per_item is not None:
                ct = build_injection_text(cases_per_item[i])

            user_texts.append(build_user_text(it["user"], deps, reports, ct))

        # 批量推理
        parsed[agent], raws[agent] = run_stage(
            llm, sp, tok, sys_prompt, lora_reqs[agent], user_texts, max_input, agent
        )

    # 收集结果
    print("[eval] writing results", flush=True)
    with open(out_file, "a", encoding="utf-8") as f:
        for i, it in enumerate(todo):
            gold = it["gold_letter"]

            # 计算 top1
            if "A4" in active_agents:
                p4 = parsed["A4"][i]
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
                    "a4_ranking": ranking,
                    "variant": variant,
                    "a1_ok": parsed.get("A1", [None]*len(todo))[i] is not None if "A1" in active_agents else None,
                    "a2_ok": parsed.get("A2", [None]*len(todo))[i] is not None if "A2" in active_agents else None,
                    "a3_ok": parsed.get("A3", [None]*len(todo))[i] is not None if "A3" in active_agents else None,
                    "a4_ok": p4 is not None,
                    "a4_preview": raws.get("A4", [""]*len(todo))[i][:300],
                    "use_retrieval": bool(args.use_retrieval),
                    "n_retrieved_cases": len(cases_per_item[i]) if cases_per_item is not None else 0,
                }
            elif "A3" in active_agents:
                # V4: A3 score 聚合
                p3 = parsed["A3"][i]
                scored = compute_v4_ranking(p3)
                top = scored[0][0] if scored else None
                correct = (top == gold)
                status = "ok" if p3 is not None else "error"
                rec = {
                    "status": status,
                    "QuestionId": it["QuestionId"],
                    "gold_letter": gold,
                    "student_top_letter": top,
                    "correct": correct,
                    "disputed": False,
                    "a3_scores": [{"candidate": c, "score": s} for c, s in scored],
                    "ranking_method": "a3_score_sum",
                    "variant": variant,
                    "a1_ok": parsed.get("A1", [None]*len(todo))[i] is not None if "A1" in active_agents else None,
                    "a2_ok": parsed.get("A2", [None]*len(todo))[i] is not None if "A2" in active_agents else None,
                    "a3_ok": p3 is not None,
                    "a4_ok": None,
                    "a3_preview": raws.get("A3", [""]*len(todo))[i][:300],
                    "use_retrieval": bool(args.use_retrieval),
                    "n_retrieved_cases": len(cases_per_item[i]) if cases_per_item is not None else 0,
                }
            else:
                rec = {
                    "status": "error",
                    "QuestionId": it["QuestionId"],
                    "gold_letter": gold,
                    "student_top_letter": None,
                    "correct": False,
                    "variant": variant,
                }

            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"[eval] results appended to {out_file}", flush=True)

    # 统计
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
        print(f"[eval] ===== RESULT (variant={variant}) =====", flush=True)
        print(f"[eval] n={len(recs)} top1_acc={acc:.4f} disputed_rate={disp:.4f} error_rate={err:.4f}", flush=True)
        print(f"[eval] teacher baseline: acc=0.6399 disputed_rate=0.2567 (n=1858)", flush=True)
    else:
        print("[eval] no results to summarize", flush=True)


if __name__ == "__main__":
    main()
