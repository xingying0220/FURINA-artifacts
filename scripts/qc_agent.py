#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""单个 agent 的 LoRA adapter 质检
- 用 vLLM 加载基座 + 指定 adapter，跑 n 道 val 题
- 检查：JSON 解析率、schema 合规率、必填字段
- A4 额外算 top1 acc（有 gold）
- 结果写 QC report JSON + 退出码（0=PASS, 1=FAIL）
用法: python qc_agent.py --agent A2 --tag t3ret --n 100
"""
import os, sys, json, argparse

from retriever import shrink_candidates

MODEL_PATH = "/root/autodl-tmp/models/Qwen3.8-27B"
VAL_PAYLOADS = "/root/autodl-tmp/val_payloads.jsonl"
ADAPTER_BASE = "/root/autodl-tmp/adapters"
QC_DIR = "/root/autodl-tmp/qc_reports"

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
           "Given the question, candidates, A1 profile and A2 examinations, score EACH candidate 1-5 overall, "
           "weighing: timeliness, generality, depth/WHY, completeness/failure modes, alternatives, sycophancy. "
           "Provide one concise concern <=25 words explaining the single biggest weakness or 'none' if none. "
           + COMMON +
           'Schema: {"critiques": {"X": {"score": 3, "concern": ""}}}'),
    "A4": ("You are the A4 Arbiter of a Stack Overflow answer arbitration pipeline. "
           "Given the question, candidates and the A1/A2/A3 reports, rank candidates by p_best summing to 1.0 "
           "using only the three reports; reason <=12 words each. "
           "disputed=true iff top two p_best differ by <0.15. "
           + COMMON +
           'Schema: {"ranking": [{"candidate": "X", "p_best": 0.0, "reason": ""}], '
           '"disputed": false, "dispute_reason": ""}'),
}

REQUIRED_KEY = {"A1": "profile", "A2": "examinations", "A3": "critiques", "A4": "ranking"}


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
    frag = text[start:]
    # 首选：按未闭合深度补 }（A3 实测有 ~2/3 输出仅缺最后一个 }；与 eval_student_pipeline 一致）
    if depth > 0:
        try:
            return json.loads(frag.rstrip() + "}" * depth)
        except Exception:
            pass
    for extra in ['"}]}', '"}', '"}]}}', '"}]}}}}', '"]}', '"}}']:
        try:
            return json.loads(frag + extra)
        except Exception:
            pass
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", required=True, choices=["A1", "A2", "A3", "A4"])
    ap.add_argument("--tag", default="t3ret")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--adapter", default=None, help="override adapter path (e.g. checkpoint dir)")
    ap.add_argument("--pass_parse", type=float, default=0.90, help="parse-rate pass threshold")
    ap.add_argument("--cand_chars", type=int, default=0,
                    help="候选正文截断字符数，与覆盖修复版训练同口径；0=不截断")
    args = ap.parse_args()

    agent = args.agent
    adapter_path = args.adapter or os.path.join(ADAPTER_BASE, f"{agent}_{args.tag}_seed{args.seed}")
    # train_qlora.py 把 PEFT adapter 存在 <adapter_dir>/final，自动下钻
    if not os.path.exists(os.path.join(adapter_path, "adapter_config.json")):
        if os.path.isdir(os.path.join(adapter_path, "final")):
            adapter_path = os.path.join(adapter_path, "final")
    if not os.path.isdir(adapter_path) or not os.path.exists(os.path.join(adapter_path, "adapter_config.json")):
        print(f"ADAPTER NOT FOUND: {adapter_path}", flush=True)
        sys.exit(1)

    os.makedirs(QC_DIR, exist_ok=True)

    # 预检：等 GPU 显存真正释放（训练进程退出后驱动回收可能滞后），最多等 10 分钟
    import time, subprocess
    for _ in range(60):
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True)
        try:
            used = int(r.stdout.strip().splitlines()[0])
        except Exception:
            used = 99999
        if used < 2000:
            print(f"GPU free (used={used} MiB)", flush=True)
            break
        print(f"GPU still busy (used={used} MiB), waiting 10s ...", flush=True)
        time.sleep(10)

    # 加载 val payloads（前 n 条，QC 求快不求全）
    items = []
    with open(VAL_PAYLOADS, encoding="utf-8") as f:
        for line in f:
            try:
                items.append(json.loads(line))
            except Exception:
                pass
            if len(items) >= args.n:
                break
    print(f"QC items: {len(items)}", flush=True)

    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    llm = LLM(
        model=MODEL_PATH,
        quantization="mxfp4",
        quantization_config={"ignore": ["visual*", "*vision*"]},
        gpu_memory_utilization=0.93,
        max_model_len=8192,
        enforce_eager=True,
        trust_remote_code=True,
        enable_lora=True,
        max_loras=1,
        max_lora_rank=32,
        limit_mm_per_prompt={"image": 0, "video": 0},
    )
    sp = SamplingParams(temperature=0, max_tokens=1024)
    lora = LoRARequest(agent, 1, adapter_path)

    # 关键：Qwen3.5 默认思考模式会先生成长推理。显式关闭思考，与 eval_student_pipeline.py 一致
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)

    key = REQUIRED_KEY[agent]

    # 预渲染所有 prompt（关闭思考），一次性批量推理
    prompts = []
    for it in items:
        user_text = shrink_candidates(it["user"], args.cand_chars)
        msgs = [{"role": "system", "content": SYS[agent]},
                {"role": "user", "content": user_text}]
        prompts.append(tok.apply_chat_template(msgs, tokenize=False,
                                               add_generation_prompt=True,
                                               enable_thinking=False))
    print("generating (batched)...", flush=True)
    outputs = llm.generate(prompts, sp, lora_request=lora)

    n_parsed, n_schema, n_total, n_correct = 0, 0, 0, 0
    cand_coverage = []

    for idx, (it, req) in enumerate(zip(items, outputs)):
        out = req.outputs[0].text
        n_total += 1
        data = extract_json(out)
        if data is None:
            continue
        n_parsed += 1
        if key in data:
            n_schema += 1
            # A2/A3: 检查候选覆盖
            cmap = it.get("cand_map", {})
            if cmap and isinstance(data.get(key), dict):
                cov = len(set(data[key].keys()) & set(cmap.keys())) / len(cmap)
                cand_coverage.append(cov)
            if agent == "A4":
                gold = it.get("gold_letter")
                if gold and data["ranking"]:
                    if data["ranking"][0].get("candidate") == gold:
                        n_correct += 1
        if (idx + 1) % 20 == 0:
            print(f"  [{idx+1}/{len(items)}] parsed={n_parsed}/{n_total}", flush=True)

    parse_rate = n_parsed / max(n_total, 1)
    schema_rate = n_schema / max(n_total, 1)
    report = {
        "agent": agent, "tag": args.tag, "n": n_total,
        "parse_rate": round(parse_rate, 4),
        "schema_rate": round(schema_rate, 4),
        "cand_coverage_mean": round(sum(cand_coverage) / len(cand_coverage), 4) if cand_coverage else None,
        "adapter": adapter_path,
    }
    if agent == "A4":
        report["top1_acc"] = round(n_correct / max(n_total, 1), 4)
    report["PASS"] = parse_rate >= args.pass_parse and schema_rate >= args.pass_parse

    out_path = os.path.join(QC_DIR, f"qc_{agent}_{args.tag}.json")
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(json.dumps(report, indent=2), flush=True)
    sys.exit(0 if report["PASS"] else 1)


if __name__ == "__main__":
    main()
