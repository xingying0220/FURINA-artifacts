#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""统一路由器：单底座 vLLM + 5 个 LoRA 适配器按请求切换（零训练双能力）
- select   路由：记录带 cand_map>=2 且有 user -> A1画像 -> A2核验 -> A3批判 -> A4仲裁，
           route_t=0.3 票数兜底（与 eval_student_pipeline 完全同构，复用其 run_stage/SYS）
- generate 路由：无候选 -> BGE-M3 检索 top-3 已解决案例 -> A5 适配器按训练同款模板写完整答案
- 票数：payload 内嵌 votes（CV 场景）直接用；无内嵌票数则按全 0 处理（margin=0，纯 A4 分析）
- 断点续跑：已写入输出的 QuestionId 跳过

用法:
  python scripts/unified_router.py --payloads router_input.jsonl --out router_output.jsonl --n 8
  python scripts/unified_router.py --payloads val_payloads.jsonl --only select
  python scripts/unified_router.py --payloads A5_val.jsonl --only generate
  python scripts/unified_router.py --payloads router_input.jsonl --dry_run   # 不加载 vLLM
"""
import os, json, re, time, argparse
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest

from retriever import Retriever, build_injection_text, shrink_candidates
from eval_student_pipeline import (SYS, run_stage, build_prompt,
                                   vote_stats_from_letters, compact)

MODEL27B = "/root/autodl-tmp/models/Qwen3.8-27B"
ADAPTER_BASE = "/root/autodl-tmp/adapters"
VAL_PAYLOADS = "/root/autodl-tmp/val_payloads.jsonl"
A5_VAL = "/root/autodl-tmp/sft_data_a5/A5_val.jsonl"
ROUTE_T = 0.3
SEL_MAX_TOKENS = 1024
GEN_MAX_TOKENS = 1600

# ---- A5 生成模板（与 prepare_sft_data_a5.py 训练格式逐字一致）----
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

TITLE_CHARS = 200
QBODY_CHARS = 1500
SIM_MIN = 0.6
TOPK = 3


def truncate_train(s, n):
    s = s or ""
    return s if len(s) <= n else s[:n] + " ...[truncated]"


def format_cases_a5(cases):
    """训练同款案例段格式（prepare_sft_data_a5.format_cases）"""
    if not cases:
        return ("(no case with similarity >= 0.6 — mark version-sensitive details "
                "with `# unverified: <why>`)")
    lines = []
    for i, c in enumerate(cases, 1):
        lines.append(
            f"Retrieved case #{i} (solved, accepted answer, similarity {c['sim']}): "
            f"{c['title']} --- Accepted answer excerpt: {c['accepted_excerpt']}")
    return "\n".join(lines)


def build_gen_user(title, body, cases):
    return A5_USER.format(
        title=truncate_train(str(title or ""), TITLE_CHARS),
        question_body=truncate_train(body or "", QBODY_CHARS),
        top3_cases=format_cases_a5(cases))


def parse_payload_user(user):
    """从 payload user 文本解析 title/tags/body（SO val_payloads 无结构化字段时用）"""
    m_t = re.search(r"Title: (.*)\n", user)
    m_g = re.search(r"Tags: (.*)\n", user)
    m_b = re.search(r"Question body:\n(.*?)\n\nCandidates", user, re.S)
    return ((m_t.group(1) if m_t else ""), (m_g.group(1) if m_g else ""),
            (m_b.group(1) if m_b else user))


def parse_a5_user(user):
    """从 A5_val 的 user 解析 title/body（训练数据无结构化字段）"""
    m = re.search(r"Question title: (.*)\nQuestion body: (.*?)\nRetrieved solved cases",
                  user, re.S)
    if not m:
        return "", ""
    return m.group(1), m.group(2)


def load_jsonl(path):
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def done_qids(path):
    ok = set()
    if not os.path.exists(path):
        return ok
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                rec = json.loads(line)
                ok.add(rec["QuestionId"])
            except Exception:
                pass
    return ok


def classify(rec):
    """返回 'select' | 'generate'；generate 又分 baked（预烘焙 user）与 build（需检索构造）"""
    cand = rec.get("cand_map") or {}
    if len(cand) >= 2 and rec.get("user"):
        return "select"
    return "generate"


def gen_source(rec):
    """generate 记录的 user 来源：baked（已有完整训练式 user）/ build（title+body 现检索）"""
    if rec.get("user") and "Retrieved solved cases" in rec["user"]:
        return "baked", rec["user"]
    if rec.get("title") is not None and rec.get("body") is not None:
        return "build", (rec.get("title") or "", rec.get("tags") or "", rec["body"])
    if rec.get("user"):
        t, b = parse_a5_user(rec["user"])
        if t or b:
            return "build", (t, "", b)
    return None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--payloads", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--n", type=int, default=0, help="0=全部")
    ap.add_argument("--model", default=MODEL27B)
    ap.add_argument("--tag", default="combo", help="A1-A4 适配器 tag（combo=论文主配置）")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max_model_len", type=int, default=8192)
    ap.add_argument("--gpu_mem", type=float, default=0.90)
    ap.add_argument("--route_t", type=float, default=ROUTE_T)
    ap.add_argument("--use_retrieval", action="store_true",
                    help="select 线检索注入（与 eval --use_retrieval 同义）")
    ap.add_argument("--a4_cand_chars", type=int, default=0)
    ap.add_argument("--only", choices=["select", "generate"], default=None)
    ap.add_argument("--dry_run", action="store_true",
                    help="只构造 user 不加载 vLLM（冒烟模板/路由检查）")
    args = ap.parse_args()

    items = load_jsonl(args.payloads)
    if args.n:
        items = items[:args.n]
    out_file = args.out or os.path.join(
        os.path.dirname(args.payloads) or ".",
        "router_output_" + os.path.basename(args.payloads))
    done = done_qids(out_file)
    todo = [it for it in items if it["QuestionId"] not in done]
    sel = [it for it in todo if classify(it) == "select"]
    gen = [it for it in todo if classify(it) == "generate"]
    if args.only:
        sel = sel if args.only == "select" else []
        gen = gen if args.only == "generate" else []
    print(f"[router] total={len(items)} done={len(done)} todo={len(todo)} "
          f"select={len(sel)} generate={len(gen)} out={out_file}", flush=True)

    # ---- adapter 路径（A5 固定 A5_v1 tag）----
    adapters = {}
    for a in ["A1", "A2", "A3", "A4"]:
        p = os.path.join(ADAPTER_BASE, f"{a}_{args.tag}_seed{args.seed}", "final")
        assert os.path.exists(os.path.join(p, "adapter_model.safetensors")), f"adapter missing: {p}"
        adapters[a] = p
    p5 = os.path.join(ADAPTER_BASE, f"A5_A5_v1_seed{args.seed}", "final")
    assert os.path.exists(os.path.join(p5, "adapter_model.safetensors")), f"adapter missing: {p5}"
    adapters["A5"] = p5
    print(f"[router] adapters: { {k: os.path.basename(os.path.dirname(v)) for k, v in adapters.items()} }",
          flush=True)

    # ---- generate 线 user 构造（检索只跑一次）----
    gen_users, gen_meta = {}, {}
    builds = [it for it in gen if gen_source(it)[0] == "build"]
    baked_n = len(gen) - len(builds)
    retriever = None
    if builds:
        t0 = time.time()
        retriever = Retriever()
        ritems = []
        for it in builds:
            _, src = gen_source(it)
            t, g, b = src
            ritems.append({"QuestionId": it["QuestionId"], "title": t,
                           "tags": g, "body": b})
        cases_list = retriever.retrieve_batch(ritems)
        for it, cases in zip(builds, cases_list):
            _, src = gen_source(it)
            t, g, b = src
            gen_users[it["QuestionId"]] = build_gen_user(t, b, cases)
            gen_meta[it["QuestionId"]] = {"gen_source": "build", "n_cases": len(cases)}
        print(f"[router] retrieval for {len(builds)} gen items in {time.time()-t0:.1f}s "
              f"({sum(1 for c in cases_list if c)}/{len(builds)} with cases)", flush=True)
    for it in gen:
        kind, src = gen_source(it)
        if kind == "baked":
            gen_users[it["QuestionId"]] = src
            gen_meta[it["QuestionId"]] = {"gen_source": "baked", "n_cases": None}
    print(f"[router] gen users ready: build={len(builds)} baked={baked_n}", flush=True)

    # ---- select 线 user 构造 ----
    sel_users, sel_meta = {}, {}
    if sel and args.use_retrieval:
        if retriever is None:
            retriever = Retriever()
        ritems = []
        for it in sel:
            t, g, b = (it.get("title"), it.get("tags"), it.get("body"))
            if t is None:
                t, g, b = parse_payload_user(it["user"])
            ritems.append({"QuestionId": it["QuestionId"], "title": t,
                           "tags": g, "body": b})
        cases_list = retriever.retrieve_batch(ritems)
        for it, cases in zip(sel, cases_list):
            sel_meta[it["QuestionId"]] = cases
        print(f"[router] select retrieval: {sum(1 for c in cases_list if c)}/{len(sel)} with cases",
              flush=True)

    if args.dry_run:
        for it in sel[:2]:
            print(f"\n===== SELECT USER qid={it['QuestionId']} (len={len(it['user'])}) =====\n"
                  f"{it['user'][:800]}", flush=True)
        for it in gen[:2]:
            u = gen_users[it["QuestionId"]]
            print(f"\n===== GEN USER ({gen_meta[it['QuestionId']]['gen_source']}) "
                  f"qid={it['QuestionId']} (len={len(u)}) =====\n{u[:800]}", flush=True)
        print("\n[router] dry_run OK (no vLLM loaded)", flush=True)
        return

    if not todo:
        print("[router] nothing to do", flush=True)
    else:
        print(f"[router] loading vLLM {args.model} with 5 LoRAs", flush=True)
        t0 = time.time()
        llm_kw = dict(
            model=args.model, quantization="mxfp4", tensor_parallel_size=1,
            gpu_memory_utilization=args.gpu_mem, max_model_len=args.max_model_len,
            enforce_eager=True, trust_remote_code=True, enable_lora=True,
            max_loras=1, max_cpu_loras=4, max_lora_rank=32,
            limit_mm_per_prompt={"image": 0, "video": 0},
        )
        llm_kw["quantization_config"] = {"ignore": ["visual*", "*vision*"]}
        llm = LLM(**llm_kw)
        print(f"[router] model loaded in {time.time()-t0:.1f}s", flush=True)
        tok = llm.get_tokenizer()
        max_input_sel = args.max_model_len - SEL_MAX_TOKENS - 64
        max_input_gen = args.max_model_len - GEN_MAX_TOKENS - 64
        lora = {a: LoRARequest(a, i + 1, adapters[a]) for i, a in
                enumerate(["A1", "A2", "A3", "A4", "A5"])}
        sp_sel = SamplingParams(temperature=0, max_tokens=SEL_MAX_TOKENS)
        sp_gen = SamplingParams(temperature=0, max_tokens=GEN_MAX_TOKENS)

        with open(out_file, "a", encoding="utf-8") as f:
            # ================= select 线 =================
            if sel:
                ids = [it["QuestionId"] for it in sel]
                a1_users = [it["user"] for it in sel]
                a1_parsed, _ = run_stage(llm, sp_sel, tok, "A1", lora["A1"],
                                         a1_users, max_input_sel, "A1")
                a2_users = []
                for it, p1 in zip(sel, a1_parsed):
                    u = it["user"]
                    if p1 is not None and p1.get("profile") is not None:
                        u += "\n\n[A1 Profile Report]\n" + compact(p1["profile"])
                    cs = sel_meta.get(it["QuestionId"])
                    if cs is not None:
                        u += build_injection_text(cs)
                    a2_users.append(u)
                a2_parsed, _ = run_stage(llm, sp_sel, tok, "A2", lora["A2"],
                                         a2_users, max_input_sel, "A2")
                a3_users = []
                for it, p1, p2 in zip(sel, a1_parsed, a2_parsed):
                    u = it["user"]
                    if p1 is not None and p1.get("profile") is not None:
                        u += "\n\n[A1 Profile Report]\n" + compact(p1["profile"])
                    if p2 is not None and p2.get("examinations") is not None:
                        u += "\n\n[A2 Examination Report]\n" + compact(p2["examinations"])
                    cs = sel_meta.get(it["QuestionId"])
                    if cs is not None:
                        u += build_injection_text(cs)
                    a3_users.append(u)
                a3_parsed, _ = run_stage(llm, sp_sel, tok, "A3", lora["A3"],
                                         a3_users, max_input_sel, "A3")
                a4_users = []
                for it, p1, p2, p3 in zip(sel, a1_parsed, a2_parsed, a3_parsed):
                    u = shrink_candidates(it["user"], args.a4_cand_chars)
                    if p1 is not None and p1.get("profile") is not None:
                        u += "\n\n[A1 Profile Report]\n" + compact(p1["profile"])
                    if p2 is not None and p2.get("examinations") is not None:
                        u += "\n\n[A2 Examination Report]\n" + compact(p2["examinations"])
                    votes = {c: int(v) for c, v in (it.get("votes") or {}).items()}
                    inject_a3 = p3 is not None and p3.get("critiques") is not None
                    if inject_a3 and votes:
                        _, margin_chk, _ = vote_stats_from_letters(votes)
                        vv = list(votes.values())
                        mx = max(vv)
                        if mx > 0 and vv.count(mx) == 1:
                            inject_a3 = False  # 唯一最高票段省略 A3（与 eval a3_route=votes 一致）
                    if inject_a3:
                        u += "\n\n[A3 Critique Report]\n" + compact(p3["critiques"])
                    cs = sel_meta.get(it["QuestionId"])
                    if cs is not None:
                        u += build_injection_text(cs)
                    vote_str = ", ".join(f"{c}: {votes[c]}" for c in sorted(votes)) or "(none)"
                    u += "\n\n[Vote Counts]\n" + vote_str
                    a4_users.append(u)
                a4_parsed, a4_raws = run_stage(llm, sp_sel, tok, "A4", lora["A4"],
                                               a4_users, max_input_sel, "A4")
                for i, (it, p4, raw) in enumerate(zip(sel, a4_parsed, a4_raws)):
                    votes = {c: int(v) for c, v in (it.get("votes") or {}).items()}
                    votes_q, margin, vtop = vote_stats_from_letters(votes) if votes \
                        else ({}, 0.0, None)
                    ranking = (p4 or {}).get("ranking") or []
                    top = ranking[0].get("candidate") if ranking else None
                    routed = False
                    if vtop is not None and margin >= args.route_t and top != vtop:
                        final_pick, routed = vtop, True
                    else:
                        final_pick = top
                    gold = it.get("gold_letter")
                    rec = {
                        "route": "select", "status": "ok" if p4 is not None else "error",
                        "QuestionId": it["QuestionId"], "gold_letter": gold,
                        "student_top_letter": final_pick,
                        "correct": (final_pick == gold) if gold else None,
                        "disputed": bool((p4 or {}).get("disputed")),
                        "a4_ranking": ranking, "a4_ok": p4 is not None,
                        "a1_ok": a1_parsed[i] is not None,
                        "a2_ok": a2_parsed[i] is not None,
                        "a3_ok": a3_parsed[i] is not None,
                        "a4_preview": raw[:300], "votes": votes_q,
                        "vote_margin": round(margin, 4), "vote_top_letter": vtop,
                        "routed": routed,
                    }
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                print(f"[router] select done: {len(sel)}", flush=True)

            # ================= generate 线 =================
            if gen:
                gen_ok = [it for it in gen if gen_users.get(it["QuestionId"])]
                prompts = [build_prompt(tok, A5_SYSTEM, gen_users[it["QuestionId"]])
                           for it in gen_ok]
                outputs = llm.generate(prompts, sp_gen, lora_request=lora["A5"])
                for it, out in zip(gen_ok, outputs):
                    text = out.outputs[0].text
                    meta = gen_meta[it["QuestionId"]]
                    rec = {
                        "route": "generate", "status": "ok" if text.strip() else "error",
                        "QuestionId": it["QuestionId"],
                        "gen_source": meta["gen_source"], "n_cases": meta["n_cases"],
                        "answer": text, "user": gen_users[it["QuestionId"]],
                    }
                    if it.get("target"):
                        rec["target"] = it["target"]
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                for it in gen:
                    if it["QuestionId"] not in gen_users:
                        f.write(json.dumps({
                            "route": "generate", "status": "error",
                            "QuestionId": it["QuestionId"],
                            "gen_source": None, "n_cases": None, "answer": "",
                            "user": "",
                        }, ensure_ascii=False) + "\n")
                f.flush()
                print(f"[router] generate done: {len(gen_ok)}/{len(gen)}", flush=True)

    # ---- 汇总 ----
    recs = load_jsonl(out_file)
    sel_recs = [r for r in recs if r.get("route") == "select"
                and r["QuestionId"] in {it["QuestionId"] for it in sel}]
    gen_recs = [r for r in recs if r.get("route") == "generate"
                and r["QuestionId"] in {it["QuestionId"] for it in gen}]
    print("[router] ===== SUMMARY =====", flush=True)
    if sel_recs:
        acc = sum(1 for r in sel_recs if r.get("correct")) / len(sel_recs)
        err = sum(1 for r in sel_recs if r.get("status") == "error") / len(sel_recs)
        print(f"[router] select: n={len(sel_recs)} acc={acc:.4f} error_rate={err:.4f}",
              flush=True)
    if gen_recs:
        ncs = [r["n_cases"] for r in gen_recs if r["n_cases"] is not None]
        avg = sum(ncs) / len(ncs) if ncs else 0
        print(f"[router] generate: n={len(gen_recs)} avg_cases={avg:.2f} "
              f"empty_answer={sum(1 for r in gen_recs if not r['answer'].strip())}",
              flush=True)


if __name__ == "__main__":
    main()
