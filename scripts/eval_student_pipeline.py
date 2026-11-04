#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""学生 M1 + LoRA(A1-A4) 全流水线评测
- 加载 Qwen3.8-27B (mxfp4) + 4 个 agent LoRA adapter
- 对 val 每题依次跑 A1画像 -> A2核验 -> A3批判 -> A4仲裁
- 下游 agent 输入拼入上游报告（与 prepare_sft_data_t3.py 一致）
- 提取 A4 ranking top1，与 gold_letter 比较
- JSON 解析失败记为错误(正确=False)，与教师评测一致
- 断点续跑：已写入结果的 qid 跳过
"""
import os, sys, json, argparse, time
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest

from retriever import shrink_candidates

MODEL_PATH = "/root/autodl-tmp/models/Qwen3.8-27B"
VAL_PAYLOADS = "/root/autodl-tmp/val_payloads.jsonl"
ADAPTER_BASE = "/root/autodl-tmp/adapters"
PARQUETS = ["/root/autodl-tmp/data/2024.parquet",
            "/root/autodl-tmp/data/2025.parquet",
            "/root/autodl-tmp/data/2026.parquet"]

COMMON = ("HARD RULES: votes, posting time, answer order and answer length are never evidence; "
          "do not invent APIs, versions or behaviors not stated in the input. Be extremely terse; "
          "this is machine-reading data, not prose. Return exactly one compact JSON object, no fences, no extra text. ")

SYS = {
    "A1": ("You are the A1 Profiler of a Stack Overflow answer arbitration pipeline. "
           "Given a question with candidate answers, extract intent, explicit/strongly-implied version constraints, "
           "success criteria (distinguish the BLOCKING need: error gone / code runs / problem unblocked, "
           "from the IDEAL correct solution; an answer that removes the blocker is acceptable even if semantically imperfect), "
           "possible X-Y problem; all grounded in the question; one quoted evidence <=15 words. "
           + COMMON +
           'Schema: {"profile": {"intent_type": "bug_fix|how_to|conceptual|code_review|other", '
           '"version_constraints": [], "success_criteria": "...", "xy_problem_suspected": false, '
           '"evidence": "...", "confidence": "high|medium|low"}}'),
    "A2": ("You are the A2 Examiner of a Stack Overflow answer arbitration pipeline. "
           "Given the question, candidates and the A1 profile report, examine EACH candidate: "
           "code_verifiable = pass|fail|unverifiable; at most 2 issues, each <=12 words with a short quoted snippet; "
           "version_consistency <=10 words. "
           "STRONG CLAIM RULE: marking 'fail' for 'API does not exist', 'fails to compile', 'syntax error', "
           "'logic error' or 'wrong output' REQUIRES a verbatim quote from the answer proving the defect. "
           "If you cannot cite the exact snippet, mark 'unverifiable' — never assert a defect from memory alone. "
           "FAIL SEVERITY: 'fail' is only for BLOCKING defects (runtime crash, wrong output, non-existent API, "
           "syntax error) proven by a quote. Style, robustness, edge cases, incompleteness or depth concerns "
           "are non-blocking — the candidate stays 'pass'. "
           "RETRIEVED CASES ARE NOT EVIDENCE: similar-question excerpts are context only; never infer that an "
           "API or behavior exists in the CURRENT candidate from them — judge the answer text alone. "
           + COMMON +
           'Schema: {"examinations": {"X": {"code_verifiable": "pass|fail|unverifiable", "issues": [], '
           '"version_consistency": ""}}}'),
    "A3": ("You are the A3 Devil's Advocate of a Stack Overflow answer arbitration pipeline. "
           "Given the question, candidates, A1 profile and A2 examinations, score EACH candidate 1-5 overall, "
           "weighing: timeliness, generality, depth/WHY, completeness/failure modes, alternatives, sycophancy. "
           "Provide one concise concern <=25 words explaining the single biggest weakness or 'none' if none. "
           "If the answer directly removes the user's blocker per A1, note that in the concern even if flaws exist. "
           + COMMON +
           'Schema: {"critiques": {"X": {"score": 3, "concern": ""}}}'),
    "A4": ("You are the A4 Arbiter of a Stack Overflow answer arbitration pipeline. "
           "Given the question, candidates, vote counts, and the A1/A2/A3 reports, "
           "rank candidates by p_best summing to 1.0. "
           "VOTE STRATEGY: compute vote_margin = (top_votes - second_votes) / max(total_votes,1). "
           "If vote_margin >= 0.3 (community consensus): the top-voted candidate gets p_best >= 0.7 "
           "UNLESS A2 marks it 'fail' with a verbatim-quoted defect. "
           "If vote_margin < 0.15 (dead heat): votes carry no information; rank purely by A1/A2/A3 analysis. "
           "Otherwise: analysis primary; if your top-2 are within 0.1, break the tie toward higher votes. "
           "ARITY EFFECT: when 4+ candidates are listed, p_best spreads thin and p_margin is diluted — "
           "in that case lean more on the vote ranking within the middle band. "
           "INTENT MODIFIER: if A1 intent=conceptual, the vote prior is stronger (community consensus on "
           "factual questions is reliable); if intent=bug_fix, weight A2 verification more heavily. "
           "SINGLE-PASS RULE: if exactly one candidate has A2 code_verifiable=pass and no other is pass, "
           "give it p_best >= 0.6 even against the vote prior. "
           "ZERO-VOTE RULE: zero votes are negative evidence — a zero-vote candidate is far less likely "
           "to be best than a voted one; never rank a zero-vote candidate first unless it is the only A2 pass. "
           "A2-VERIFICATION PRIORITY: A2 pass/fail outweighs A3 quality scoring. "
           "If A2 marks a candidate 'pass' (code runs, meets core needs), do NOT demote it based on "
           "A3's quality/elegance critiques alone. "
           "If you suspect 'syntax error', 'invalid API', or 'fails to compile', require A2 to have "
           "quoted the exact failing line; absent such a quote, treat the candidate as not-failed. "
           "CONFIDENCE: if both candidates have defensible points, cap top1 p_best at 0.75. "
           "reason <=12 words each. "
           "disputed=true iff top two p_best differ by <0.15. "
           "HARD RULES: posting time, answer order and length are never evidence; "
           "do not invent APIs, versions or behaviors not stated in the input. "
           "Be extremely terse; this is machine-reading data, not prose. "
           "Return exactly one compact JSON object, no fences, no extra text. "
           'Schema: {"ranking": [{"candidate": "X", "p_best": 0.0, "reason": ""}], '
           '"disputed": false, "dispute_reason": ""}'),
}


def compact(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def build_score_map():
    import pandas as pd
    score_map = {}
    for pq in PARQUETS:
        df = pd.read_parquet(pq, columns=["Id", "Score"])
        for _, row in df.iterrows():
            score_map[int(row["Id"])] = int(row["Score"])
    return score_map


def extract_json(text):
    """从模型输出中抽取第一个完整 JSON 对象。
    若模型提前停止导致 JSON 不完整（缺少闭合括号），尝试自动补全。
    """
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    in_str = False
    esc = False
    last_valid_pos = start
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
    # 模型提前停止，JSON 未闭合：尝试补全缺少的 }
    if depth > 0:
        candidate = text[start:].rstrip()
        # 若截断在字符串中间，先截掉未闭合的字符串部分
        if in_str:
            # 找最后一个完整的键值对结尾（}或,前的位置）
            cut = candidate.rfind('"}')
            if cut >= 0:
                candidate = candidate[:cut + 2]
            else:
                # 没有完整的键值对，截到最后一个 }
                cut = candidate.rfind('}')
                if cut >= 0:
                    candidate = candidate[:cut + 1]
                else:
                    return None
        # 去掉末尾不完整的 token（如逗号、冒号、未闭合的键）
        while candidate and candidate[-1] in ',:"':
            candidate = candidate[:-1]
        # 重新计算 depth
        d = 0
        in_s = False
        esc = False
        for ch in candidate:
            if in_s:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_s = False
            else:
                if ch == '"':
                    in_s = True
                elif ch == "{":
                    d += 1
                elif ch == "}":
                    d -= 1
        if d > 0:
            candidate += "}" * d
        try:
            return json.loads(candidate)
        except Exception:
            pass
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


def vote_stats(score_map, cand_map, votes_override=None):
    """返回 (votes_by_letter, vote_margin, top_voted_letter)。
    votes_override（payload 内嵌 votes，CV 场景）存在时直接使用。"""
    if votes_override:
        return vote_stats_from_letters({c: int(v) for c, v in votes_override.items()})
    votes = {}
    for c, aid in (cand_map or {}).items():
        try:
            votes[c] = int(score_map.get(int(aid), 0))
        except Exception:
            votes[c] = 0
    return vote_stats_from_letters(votes)


def vote_stats_from_letters(votes):
    ordered = sorted(votes.values(), reverse=True)
    top = ordered[0] if ordered else 0
    second = ordered[1] if len(ordered) > 1 else 0
    total = sum(max(v, 0) for v in votes.values())
    margin = (top - second) / max(total, 1)
    tops = [c for c, v in votes.items() if v == top]
    return votes, margin, (tops[0] if tops else None)


def votes_of(it, score_map):
    """返回 letter->score。payload 内嵌 votes（CV 等无 parquet 辅助表的场景）优先，
    否则按 cand_map 查 SO parquet score_map。"""
    pv = it.get("votes")
    if pv:
        return {c: int(v) for c, v in pv.items()}
    return {c: int(score_map.get(int(aid), 0))
            for c, aid in (it.get("cand_map", {}) or {}).items()}


def _cache_path(cache_dir, tag, stage):
    return os.path.join(cache_dir, f"{tag}_{stage}.jsonl")


def save_stage_cache(cache_dir, tag, stage, todo, parsed, raws):
    if not cache_dir:
        return
    os.makedirs(cache_dir, exist_ok=True)
    p = _cache_path(cache_dir, tag, stage)
    with open(p, "w", encoding="utf-8") as f:
        for it, obj, raw in zip(todo, parsed, raws):
            f.write(json.dumps(
                {"QuestionId": it["QuestionId"], "parsed": obj, "raw": raw},
                ensure_ascii=False) + "\n")
    print(f"[cache] saved {stage} -> {p} ({len(todo)})", flush=True)


def load_stage_cache(cache_dir, tag, stage, todo):
    if not cache_dir:
        return None
    p = _cache_path(cache_dir, tag, stage)
    if not os.path.exists(p):
        return None
    m = {}
    with open(p, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            m[r["QuestionId"]] = (r["parsed"], r["raw"])
    parsed, raws, miss = [], [], 0
    for it in todo:
        v = m.get(it["QuestionId"])
        if v is None:
            miss += 1
            parsed.append(None)
            raws.append("")
        else:
            parsed.append(v[0])
            raws.append(v[1])
    print(f"[cache] loaded {stage} from {p} miss={miss}", flush=True)
    return parsed, raws


def save_cases_cache(cache_dir, tag, todo, cases):
    if not cache_dir:
        return
    os.makedirs(cache_dir, exist_ok=True)
    p = os.path.join(cache_dir, f"{tag}_RET.json")
    m = {str(it["QuestionId"]): c for it, c in zip(todo, cases)}
    with open(p, "w", encoding="utf-8") as f:
        json.dump(m, f, ensure_ascii=False)
    print(f"[cache] saved RET -> {p}", flush=True)


def load_cases_cache(cache_dir, tag, todo):
    if not cache_dir:
        return None
    p = os.path.join(cache_dir, f"{tag}_RET.json")
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as f:
        m = json.load(f)
    cases, miss = [], 0
    for it in todo:
        c = m.get(str(it["QuestionId"]))
        if c is None:
            miss += 1
            cases.append([])
        else:
            cases.append(c)
    print(f"[cache] loaded RET from {p} miss={miss}", flush=True)
    return cases


def run_stage_sc(llm, sp, tok, agent, lora_req, user_texts, max_input,
                 stage_name, n_samples):
    """自洽采样：每题 n_samples 个样本，按 top1 多数票（次按平均p_best）聚合"""
    prompts, indices = [], []
    for i, ut in enumerate(user_texts):
        if ut is None:
            continue
        p = build_prompt(tok, SYS[agent], ut)
        n_tok = len(tok.encode(p))
        if n_tok > max_input:
            continue
        prompts.append(p)
        indices.append(i)
    print(f"  [{stage_name}-SC] valid={len(prompts)} skipped={len(user_texts)-len(prompts)} "
          f"n_samples={n_samples}", flush=True)
    parsed = [None] * len(user_texts)
    raws = [""] * len(user_texts)
    if not prompts:
        return parsed, raws
    sp_sc = SamplingParams(temperature=0.7, top_p=0.95, n=n_samples,
                           max_tokens=sp.max_tokens)
    outputs = llm.generate(prompts, sp_sc, lora_request=lora_req)
    for idx, out in zip(indices, outputs):
        sample_ranks = []
        first_text = ""
        for j, o in enumerate(out.outputs):
            if j == 0:
                first_text = o.text
            obj = extract_json(o.text)
            rk = (obj or {}).get("ranking") or []
            if rk:
                sample_ranks.append(rk)
        raws[idx] = first_text
        if not sample_ranks:
            parsed[idx] = None
            continue
        # 聚合：top1 计数 -> 平均 p_best
        top1_count = {}
        p_sum, p_n = {}, {}
        reasons = {}
        for rk in sample_ranks:
            t1 = rk[0].get("candidate")
            top1_count[t1] = top1_count.get(t1, 0) + 1
            reasons.setdefault(t1, rk[0].get("reason", ""))
            for e in rk:
                c = e.get("candidate")
                try:
                    pv = float(e.get("p_best", 0))
                except Exception:
                    pv = 0
                p_sum[c] = p_sum.get(c, 0) + pv
                p_n[c] = p_n.get(c, 0) + 1
        order = sorted(top1_count.keys(),
                       key=lambda c: (top1_count[c], p_sum.get(c, 0)),
                       reverse=True)
        agg = []
        for c in order:
            mean_p = p_sum.get(c, 0) / max(p_n.get(c, 1), 1)
            agg.append({"candidate": c, "p_best": round(mean_p, 3),
                        "reason": (reasons.get(c) or "")[:200]})
        parsed[idx] = {"ranking": agg, "sc_top1_count": top1_count}
    return parsed, raws


def run_stage(llm, sp, tok, agent, lora_req, user_texts, max_input, stage_name):
    """批量跑一个 agent 阶段，返回 (parsed_objs, raw_texts)，失败为 None"""
    prompts = []
    indices = []
    for i, ut in enumerate(user_texts):
        if ut is None:
            continue
        p = build_prompt(tok, SYS[agent], ut)
        n_tok = len(tok.encode(p))
        if n_tok > max_input:
            continue  # 超长跳过，该题最终记为错误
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
    ap.add_argument("--tag", type=str, default="", help="adapter tag, '' for T1, 't3' for T3")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n", type=int, default=1858, help="number of val questions")
    ap.add_argument("--max_model_len", type=int, default=8192)
    ap.add_argument("--max_tokens", type=int, default=1024)
    ap.add_argument("--gpu_mem", type=float, default=0.90)
    ap.add_argument("--out", type=str, default=None)
    ap.add_argument("--use_retrieval", action="store_true",
                    help="启用 BGE-M3+FAISS 检索注入到 A2/A3/A4（绝不注入 A1）")
    ap.add_argument("--a4_cand_chars", type=int, default=0,
                    help="A4 覆盖修复：每个候选正文截断字符数，0=不截断")
    ap.add_argument("--a4_ret_topk", type=int, default=0,
                    help="A4 覆盖修复：检索案例保留条数，0=全部")
    ap.add_argument("--a4_ret_chars", type=int, default=0,
                    help="A4 覆盖修复：检索 excerpt 二次截断字符数，0=不截断")
    ap.add_argument("--payloads", type=str, default=VAL_PAYLOADS,
                    help="payload jsonl（默认 val_payloads；无 accepted 队列传构建好的文件）")
    ap.add_argument("--route_t", type=float, default=0.3,
                    help="确定性票数路由阈值：vote_margin>=route_t 时强制改判票数top1；设99关闭")
    ap.add_argument("--a4_sc", type=int, default=0,
                    help="A4 自洽采样数（如5=majority-of-5），0=单次贪心")
    ap.add_argument("--cache_dir", type=str, default="",
                    help="阶段缓存目录：A1/检索/A2/A3 结果落盘复用，消融实验只重跑下游")
    ap.add_argument("--start_stage", type=str, default="A1",
                    choices=["A1", "A2", "A3", "A4"],
                    help="从哪个阶段开始（之前阶段从缓存加载）")
    ap.add_argument("--drop", type=str, default="",
                    help="下游输入中去掉的组件，逗号分隔，如 A1 / A2 / A3（推理时组件消融）")
    ap.add_argument("--a3_route", type=str, default="",
                    help="分段路由：'votes'=仅当票数非唯一最高（零票/并列）时把 A3 报告喂给 A4；'' = 始终注入")
    ap.add_argument("--model", type=str, default=MODEL_PATH,
                    help="底座模型路径（默认 27B；第二底座泛化实验传 Qwen3-14B-AWQ）")
    ap.add_argument("--quant", type=str, default="mxfp4",
                    help="vLLM 量化方式（默认 mxfp4；14B-AWQ 传 awq）")
    ap.add_argument("--a2_sys_file", type=str, default="",
                    help="A2 提示词探测：从文件读入替换 SYS['A2']；'' = 使用内置 v1.5")
    ap.add_argument("--a2_tool", type=str, default="",
                    help="工具证据注入：a2_toolcheck 产物 jsonl 路径；'' = 关闭。"
                         "开启后把 [Deterministic tool verification] 报告注入 A2 user prompt")
    ap.add_argument("--a2_tool_gate", action="store_true",
                    help="证据门控（需配合 --a2_tool）：A2 fail 若无对应候选的 static_defect "
                         "工具证据，降级为 unverifiable")
    ap.add_argument("--stop_stage", type=str, default="A4",
                    help="提前停止：'A3' = 跑完 A3 即退出（缓存重建用，跳过 A4）")
    args = ap.parse_args()

    if args.a2_sys_file:
        with open(args.a2_sys_file, encoding="utf-8") as f:
            SYS["A2"] = f.read().strip()
        print(f"[eval] A2 SYS overridden from {args.a2_sys_file} ({len(SYS['A2'])} chars)", flush=True)

    tag_part = f"{args.tag}_" if args.tag else ""
    suffix = "_retrieval" if args.use_retrieval else ""
    default_out = f"/root/autodl-tmp/student_{args.tag or 't1'}{suffix}_val_results.jsonl"
    out_file = args.out or default_out

    # adapter paths
    adapters = {}
    for a in ["A1", "A2", "A3", "A4"]:
        p = os.path.join(ADAPTER_BASE, f"{a}_{tag_part}seed{args.seed}", "final")
        assert os.path.exists(os.path.join(p, "adapter_model.safetensors")), f"adapter missing: {p}"
        adapters[a] = p
    print(f"[eval] tag={args.tag!r} seed={args.seed} n={args.n} use_retrieval={args.use_retrieval}", flush=True)
    print(f"[eval] adapters: {adapters}", flush=True)
    print(f"[eval] out_file: {out_file}", flush=True)

    items = load_payloads(args.payloads, args.n, args.seed)
    if items and items[0].get("votes"):
        # payload 内嵌票数（CV）：跳过 SO parquet score_map 加载
        score_map = {}
        print("[eval] payload carries embedded votes: score_map skipped", flush=True)
    else:
        print("[eval] loading score map...", flush=True)
        score_map = build_score_map()
        print(f"[eval] score_map: {len(score_map)} entries", flush=True)

    tool_map = None
    if args.a2_tool:
        from a2_toolcheck import render_report
        tool_map = {}
        with open(args.a2_tool, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                tool_map[r["QuestionId"]] = r
        print(f"[eval] a2_tool: {len(tool_map)} tool records from {args.a2_tool} "
              f"(gate={args.a2_tool_gate})", flush=True)

    done = done_qids(out_file)
    todo = [it for it in items if it["QuestionId"] not in done]
    print(f"[eval] total={len(items)} done={len(done)} todo={len(todo)}", flush=True)

    if todo:
        print(f"[eval] loading vLLM model {args.model} (quant={args.quant}) with 4 LoRAs", flush=True)
        t0 = time.time()
        llm_kw = dict(
            model=args.model,
            quantization=args.quant,
            tensor_parallel_size=1,
            gpu_memory_utilization=args.gpu_mem,
            max_model_len=args.max_model_len,
            enforce_eager=True,
            trust_remote_code=True,
            enable_lora=True,
            # 评测任意时刻只有 1 个 stage 在生成，仅需 1 个 adapter 驻留 GPU；
            # 其余 3 个驻留 CPU 按需换入（max_cpu_loras=4），把显存让给 KV cache。
            max_loras=1,
            max_cpu_loras=4,
            max_lora_rank=32,
            # 纯文本仲裁：禁用图像/视频模态，跳过视觉 encoder 与多模态 profiling，
            # 把显存让给 KV cache（RTX 4090 24GB 必需）
            limit_mm_per_prompt={"image": 0, "video": 0},
        )
        if args.quant == "mxfp4":
            llm_kw["quantization_config"] = {"ignore": ["visual*", "*vision*"]}
        llm = LLM(**llm_kw)
        print(f"[eval] model loaded in {time.time()-t0:.1f}s", flush=True)

        tok = llm.get_tokenizer()
        max_input = args.max_model_len - args.max_tokens - 64
        sp = SamplingParams(temperature=0, max_tokens=args.max_tokens)

        lora_reqs = {
            "A1": LoRARequest("A1", 1, adapters["A1"]),
            "A2": LoRARequest("A2", 2, adapters["A2"]),
            "A3": LoRARequest("A3", 3, adapters["A3"]),
            "A4": LoRARequest("A4", 4, adapters["A4"]),
        }

        STAGE_ORD = {"A1": 0, "A2": 1, "A3": 2, "A4": 3}
        drop = {x.strip() for x in args.drop.split(",") if x.strip()}
        ctag = args.tag or "T1"
        n_todo = len(todo)

        def need_run(stage):
            return STAGE_ORD[args.start_stage] <= STAGE_ORD[stage]

        # ---- Stage 1: A1 profile ----
        print("[eval] Stage 1/4: A1 Profiler", flush=True)
        if "A1" in drop:
            print("  [ablation] A1 dropped", flush=True)
            a1_parsed, a1_raws = [None] * n_todo, [""] * n_todo
        elif need_run("A1"):
            a1_users = [it["user"] for it in todo]
            a1_parsed, a1_raws = run_stage(
                llm, sp, tok, "A1", lora_reqs["A1"], a1_users, max_input, "A1")
            save_stage_cache(args.cache_dir, ctag, "A1", todo, a1_parsed, a1_raws)
        else:
            v = load_stage_cache(args.cache_dir, ctag, "A1", todo)
            assert v is not None, "A1 cache required but missing"
            a1_parsed, a1_raws = v

        # ---- Stage 1.5: Retriever（注入 A2/A3/A4，绝不注入 A1）----
        cases_per_item = None  # None 表示无检索
        if args.use_retrieval:
            print("[eval] Stage 1.5: Retriever (BGE-M3 + FAISS, sim>=0.6, top-3)", flush=True)
            from retriever import Retriever, build_injection_text
            cached_cases = load_cases_cache(args.cache_dir, ctag, todo)
            if cached_cases is not None:
                cases_per_item = cached_cases
            else:
                t_r0 = time.time()
                retriever = Retriever()
                cases_per_item = retriever.retrieve_batch(todo)
                print(f"[eval] retrieval done in {time.time()-t_r0:.1f}s", flush=True)
                save_cases_cache(args.cache_dir, ctag, todo, cases_per_item)
            n_with = sum(1 for c in cases_per_item if c)
            avg = sum(len(c) for c in cases_per_item) / len(cases_per_item)
            print(f"[eval] cases: {n_with}/{n_todo} with >=1, avg={avg:.2f}", flush=True)

        # ---- Stage 2: A2 examinations ----
        print("[eval] Stage 2/4: A2 Examiner", flush=True)
        if "A2" in drop:
            print("  [ablation] A2 dropped", flush=True)
            a2_parsed, a2_raws = [None] * n_todo, [""] * n_todo
        else:
            a2_users = []
            for i, (it, p1) in enumerate(zip(todo, a1_parsed)):
                u = it["user"]
                if p1 is not None:
                    prof = p1.get("profile")
                    if prof is not None:
                        u += "\n\n[A1 Profile Report]\n" + compact(prof)
                if cases_per_item is not None:
                    u += build_injection_text(cases_per_item[i])
                if tool_map is not None:
                    rec = tool_map.get(it["QuestionId"])
                    if rec is not None:
                        u += "\n\n" + render_report(rec)
                a2_users.append(u)
            if need_run("A2"):
                a2_parsed, a2_raws = run_stage(
                    llm, sp, tok, "A2", lora_reqs["A2"], a2_users, max_input, "A2")
                save_stage_cache(args.cache_dir, ctag, "A2", todo, a2_parsed, a2_raws)
            else:
                v = load_stage_cache(args.cache_dir, ctag, "A2", todo)
                assert v is not None, "A2 cache required but missing"
                a2_parsed, a2_raws = v
            if args.a2_tool_gate and tool_map is not None:
                # 证据门控：A2 fail 必须有该候选 static_defect 的工具证据，否则降级
                n_gated = 0
                for it, p2 in zip(todo, a2_parsed):
                    if p2 is None:
                        continue
                    ex = p2.get("examinations")
                    if not isinstance(ex, dict):
                        continue
                    rec = tool_map.get(it["QuestionId"])
                    for letter, exam in ex.items():
                        if not (isinstance(exam, dict)
                                and exam.get("code_verifiable") == "fail"):
                            continue
                        has_ev = (rec is not None and rec["candidates"]
                                  .get(letter, {}).get("verdict") == "static_defect")
                        if not has_ev:
                            exam["code_verifiable"] = "unverifiable"
                            exam["issues"] = []
                            n_gated += 1
                print(f"[eval] a2_tool_gate: demoted {n_gated} fail(s) without "
                      f"tool evidence", flush=True)

        # ---- Stage 3: A3 critiques ----
        print("[eval] Stage 3/4: A3 Devil's Advocate", flush=True)
        if "A3" in drop:
            print("  [ablation] A3 dropped", flush=True)
            a3_parsed, a3_raws = [None] * n_todo, [""] * n_todo
        else:
            a3_users = []
            for i, (it, p1, p2) in enumerate(zip(todo, a1_parsed, a2_parsed)):
                u = it["user"]
                if p1 is not None and p1.get("profile") is not None:
                    u += "\n\n[A1 Profile Report]\n" + compact(p1["profile"])
                if p2 is not None and p2.get("examinations") is not None:
                    u += "\n\n[A2 Examination Report]\n" + compact(p2["examinations"])
                if cases_per_item is not None:
                    u += build_injection_text(cases_per_item[i])
                a3_users.append(u)
            if need_run("A3"):
                a3_parsed, a3_raws = run_stage(
                    llm, sp, tok, "A3", lora_reqs["A3"], a3_users, max_input, "A3")
                save_stage_cache(args.cache_dir, ctag, "A3", todo, a3_parsed, a3_raws)
            else:
                v = load_stage_cache(args.cache_dir, ctag, "A3", todo)
                assert v is not None, "A3 cache required but missing"
                a3_parsed, a3_raws = v

        # ---- Stage 4: A4 ranking ----
        if STAGE_ORD[args.stop_stage] < STAGE_ORD["A4"]:
            print(f"[eval] stop_stage={args.stop_stage}: A4 skipped (cache rebuild mode)",
                  flush=True)
            return
        print("[eval] Stage 4/4: A4 Arbiter", flush=True)
        a4_users = []
        a3_injected = []
        for i, (it, p1, p2, p3) in enumerate(zip(todo, a1_parsed, a2_parsed, a3_parsed)):
            raw = shrink_candidates(it["user"], args.a4_cand_chars)
            u = raw
            if p1 is not None and p1.get("profile") is not None:
                u += "\n\n[A1 Profile Report]\n" + compact(p1["profile"])
            if p2 is not None and p2.get("examinations") is not None:
                u += "\n\n[A2 Examination Report]\n" + compact(p2["examinations"])
            cand_map = it.get("cand_map", {})
            inject_a3 = p3 is not None and p3.get("critiques") is not None
            if inject_a3 and args.a3_route == "votes":
                # 分段路由：唯一最高票段省略 A3（A3 在该段引入噪声），零票/并列段保留
                vv = list(votes_of(it, score_map).values())
                mx = max(vv) if vv else 0
                n_top = sum(1 for v in vv if v == mx)
                inject_a3 = not (mx > 0 and n_top == 1)
            if inject_a3:
                u += "\n\n[A3 Critique Report]\n" + compact(p3["critiques"])
            a3_injected.append(inject_a3)
            if cases_per_item is not None:
                u += build_injection_text(
                    cases_per_item[i], args.a4_ret_topk, args.a4_ret_chars)
            # 票数：A4 始终可见
            vv_map = votes_of(it, score_map)
            vote_str = ", ".join(f"{c}: {vv_map[c]}" for c in sorted(vv_map))
            u += "\n\n[Vote Counts]\n" + vote_str
            a4_users.append(u)
        if args.a3_route == "votes":
            print(f"[eval] a3_route=votes: A3 injected {sum(a3_injected)}/{len(a3_injected)} prompts",
                  flush=True)
        if "A4" in drop:
            # woA4 消融：跳过 A4 生成，final_pick 仅由 route_t 票数路由兜底给出
            print("  [ablation] A4 dropped (final pick = route_t vote routing only)", flush=True)
            a4_parsed = [None] * n_todo
            a4_raws = [""] * n_todo
            a3_injected = [False] * n_todo
        elif args.a4_sc and args.a4_sc > 1:
            a4_parsed, a4_raws = run_stage_sc(
                llm, sp, tok, "A4", lora_reqs["A4"], a4_users, max_input,
                "A4", args.a4_sc)
        else:
            a4_parsed, a4_raws = run_stage(llm, sp, tok, "A4", lora_reqs["A4"],
                                          a4_users, max_input, "A4")

        # 收集结果
        print("[eval] writing results", flush=True)
        with open(out_file, "a", encoding="utf-8") as f:
            for i, it in enumerate(todo):
                gold = it["gold_letter"]
                p4 = a4_parsed[i]
                ranking = (p4 or {}).get("ranking") or []
                top = ranking[0].get("candidate") if ranking else None
                # 确定性票数路由：margin>=阈值时强制采用票数top1（LoRA软遵从不可靠的兜底）
                votes_q, margin, vtop = vote_stats(score_map, it.get("cand_map", {}),
                                                   it.get("votes"))
                routed = False
                if vtop is not None and margin >= args.route_t and top != vtop:
                    final_pick = vtop
                    routed = True
                else:
                    final_pick = top
                correct = (final_pick == gold)
                status = "ok" if (p4 is not None or "A4" in drop) else "error"
                rec = {
                    "status": status,
                    "QuestionId": it["QuestionId"],
                    "gold_letter": gold,
                    "student_top_letter": final_pick,
                    "correct": correct,
                    "disputed": bool((p4 or {}).get("disputed")),
                    "a4_ranking": ranking,
                    "sc_top1_count": (p4 or {}).get("sc_top1_count"),
                    "votes": votes_q,
                    "vote_margin": round(margin, 4),
                    "vote_top_letter": vtop,
                    "routed": routed,
                    "a1_ok": a1_parsed[i] is not None,
                    "a2_ok": a2_parsed[i] is not None,
                    "a3_ok": a3_parsed[i] is not None,
                    "a4_ok": a4_parsed[i] is not None,
                    "a4_preview": a4_raws[i][:300],
                    "a3_injected": a3_injected[i],
                    "use_retrieval": bool(args.use_retrieval),
                    "n_retrieved_cases": len(cases_per_item[i]) if cases_per_item is not None else 0,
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
        print(f"[eval] ===== RESULT (tag={args.tag}) =====", flush=True)
        print(f"[eval] n={len(recs)} top1_acc={acc:.4f} disputed_rate={disp:.4f} error_rate={err:.4f}", flush=True)
        # 对比教师
        print(f"[eval] teacher baseline: acc=0.6399 disputed_rate=0.2567 (n=1858)", flush=True)
    else:
        print("[eval] no results to summarize", flush=True)


if __name__ == "__main__":
    main()
