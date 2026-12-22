#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""A5 生成分支四配置实验（GPU 侧，vLLM + 学生 LoRA）。

题集: sft_data_a5/A5_val.jsonl（A5 训练自带留出集，90 题，含 gold target，
      user 中检索案例已预烘焙 -> 各配置输入除受控变量外天然一致）。

四配置（同一 A5，temperature=0）:
  C1 single        : A5 单次起草
  C2 text_pipeline : 同一草稿 -> 学生 A2/A3 adapter 文本审查（不改稿，仅产出报告）
  C3 tool_loop     : 同一草稿 -> a2_toolcheck 确定性静态核验；
                     仅当候选 A verdict=static_defect 时把证据回注 A5 修订 1 轮，
                     否则保留原稿
  C4 no_retrieval  : 同一题，user 中检索案例段替换为无案例句后起草（推理期
                     检索消融）；原题本来就无 >=0.6 案例时复用 C1 稿并标记
  C5 hyde_retrieval: C1 稿作假设文档(HyDE) -> BGE-M3 重检索训练集 top-3 ->
                     重建案例段后重新起草（检索质量轴：C5-C4 对照检索查询
                     构造，C5-C1 对照有无检索；借鉴 Lei2025 arXiv:2507.16754）

输出 records.jsonl 每行:
  {QuestionId, title, body, target, draft, a2, a2_raw, a3, a3_raw,
   tool_verdict, tool_report, revised, revised_triggered,
   draft_noret, noret_applicable}
评测（教师闸门打分）在 eval_a5_gate.py，纯 API 不占 GPU。
"""
import argparse
import json
import os
import re
import sys
import time

BASE = "/root/autodl-tmp"
sys.path.insert(0, f"{BASE}/scripts")

ADAPTER_BASE = f"{BASE}/adapters"
A5_VAL = f"{BASE}/sft_data_a5/A5_val.jsonl"
A5_TRAIN = f"{BASE}/sft_data_a5/A5_train.jsonl"
OUT = f"{BASE}/a4gen/records.jsonl"

TITLE_RE = re.compile(r"Question title:\s*(.+?)\nQuestion body:\s*(.+?)\nRetrieved solved cases",
                      re.S)

CASES_HEADER = "Retrieved solved cases (top-3, training-set index):"
CASES_RE = re.compile(r"\nRetrieved solved cases \(top-3, training-set index\):.*\Z", re.S)
NO_CASE_LINE = (CASES_HEADER +
                " (no case with similarity >= 0.6 — mark version-sensitive details "
                "with `# unverified: <why>`)")

REVISE_INSTR = (
    "\n\n[Deterministic tool verification of your draft — static analysis only]\n"
    "{report}\n\n"
    "Revise your answer to fix ONLY the statically proven defect(s) listed above. "
    "Do not change anything that the tools did not flag, do not add disclaimers about "
    "the tools, and output the FULL revised answer as Markdown."
)


def parse_title_body(a5_user):
    m = TITLE_RE.search(a5_user)
    if m:
        return m.group(1).strip(), m.group(2).strip()
    # 退化：截前 1500 字符
    return "", a5_user[:1500]


def build_review_user(title, body, draft):
    """模拟仲裁单候选 payload（学生 A2/A3 训练时见到的格式）。"""
    return (f"Title: {title}\nTags: \nQuestion body:\n{body}\n\n"
            f"Candidates (anonymized; votes, time, order and length carry no meaning "
            f"and must be ignored):\n\n[Candidate A]\n{draft}")


def run_free(llm, sp, tok, systems, users, lora_req, max_input, tag):
    """自由文本批量生成（A5 起草/修订），返回 list[str]，超长跳过为 None。"""
    from eval_student_pipeline import build_prompt
    prompts, indices = [], []
    for i, (sy, ut) in enumerate(zip(systems, users)):
        p = build_prompt(tok, sy, ut)
        if len(tok.encode(p)) > max_input:
            continue
        prompts.append(p)
        indices.append(i)
    print(f"  [{tag}] valid={len(prompts)} skipped={len(users) - len(prompts)}", flush=True)
    outs = [""] * len(users)
    if not prompts:
        return outs
    res = llm.generate(prompts, sp, lora_request=lora_req)
    for idx, out in zip(indices, res):
        outs[idx] = out.outputs[0].text.strip()
    return outs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a5_tag", default="A5_v1")
    ap.add_argument("--combo_tag", default="combo", help="A2/A3 adapter tag")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--max_model_len", type=int, default=8192)
    ap.add_argument("--max_tokens", type=int, default=2048)
    ap.add_argument("--gpu_mem", type=float, default=0.90)
    ap.add_argument("--quant", default="mxfp4")
    ap.add_argument("--model", default=f"{BASE}/models/Qwen3.8-27B")
    ap.add_argument("--a5_val", default=A5_VAL)
    ap.add_argument("--a5_train", default=A5_TRAIN)
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()

    recs = [json.loads(l) for l in open(args.a5_val, encoding="utf-8")]
    if args.n:
        recs = recs[:args.n]
    print(f"[a4gen] {len(recs)} val questions", flush=True)

    # ---- 防泄漏断言：val qid 不得出现在 train ----
    train_qids = {json.loads(l)["QuestionId"]
                  for l in open(args.a5_train, encoding="utf-8")}
    leak = [r["QuestionId"] for r in recs if r["QuestionId"] in train_qids]
    assert not leak, f"leak: {leak[:5]}"
    print(f"[a4gen] leak check ok ({len(train_qids)} train qids)", flush=True)

    # ---- adapter 路径 ----
    def apath(agent, tag):
        p = f"{ADAPTER_BASE}/{agent}_{tag}_seed{args.seed}/final"
        assert os.path.exists(f"{p}/adapter_model.safetensors"), f"adapter missing: {p}"
        return p

    p_a5 = apath("A5", args.a5_tag)
    p_a2 = apath("A2", args.combo_tag)
    p_a3 = apath("A3", args.combo_tag)
    print(f"[a4gen] adapters A5={p_a5}\n         A2={p_a2}\n         A3={p_a3}", flush=True)

    # ---- 静态工具（CPU, 8 workers）----
    from concurrent.futures import ThreadPoolExecutor
    from a2_toolcheck import analyze_payload, render_report
    import eval_student_pipeline as esp

    # ---- vLLM ----
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    llm_kw = dict(
        model=args.model, quantization=args.quant, tensor_parallel_size=1,
        gpu_memory_utilization=args.gpu_mem, max_model_len=args.max_model_len,
        enforce_eager=True, trust_remote_code=True, enable_lora=True,
        max_loras=1, max_cpu_loras=4, max_lora_rank=32,
        limit_mm_per_prompt={"image": 0, "video": 0},
    )
    if args.quant == "mxfp4":
        llm_kw["quantization_config"] = {"ignore": ["visual*", "*vision*"]}
    llm = LLM(**llm_kw)
    tok = llm.get_tokenizer()
    max_input = args.max_model_len - args.max_tokens - 64
    sp = SamplingParams(temperature=0, max_tokens=args.max_tokens)
    lora = {
        "A5": LoRARequest("A5", 1, p_a5),
        "A2": LoRARequest("A2", 2, p_a2),
        "A3": LoRARequest("A3", 3, p_a3),
    }

    systems = [r["system"] for r in recs]
    users = [r["user"] for r in recs]

    # ---- C1: A5 单次起草（C2/C3 共用此稿，temperature=0 逐字一致）----
    t0 = time.time()
    print("[a4gen] C1 drafting...", flush=True)
    drafts = run_free(llm, sp, tok, systems, users, lora["A5"], max_input, "A5-draft")
    assert all(drafts), "empty draft(s)"
    print(f"[a4gen] C1 done in {time.time()-t0:.0f}s", flush=True)

    # ---- C4: 推理期检索消融（案例段替换为无案例句）----
    print("[a4gen] C4 no-retrieval drafting...", flush=True)
    noret_users, noret_appl = [], []
    for r in recs:
        if "(no case with similarity" in r["user"]:
            noret_users.append(None)   # 原题即无案例 -> C4 退化为 C1
            noret_appl.append(False)
        else:
            new_u, nsub = CASES_RE.subn("\n" + NO_CASE_LINE, r["user"])
            assert nsub == 1, f"cases section not found for Q{r['QuestionId']}"
            noret_users.append(new_u)
            noret_appl.append(True)
    appl_idx = [i for i, a in enumerate(noret_appl) if a]
    drafts_noret = list(drafts)
    if appl_idx:
        t_out = run_free(llm, sp, tok,
                         [systems[i] for i in appl_idx],
                         [noret_users[i] for i in appl_idx],
                         lora["A5"], max_input, "A5-noret")
        for i, txt in zip(appl_idx, t_out):
            if txt:
                drafts_noret[i] = txt
    n_changed = sum(1 for i in appl_idx if drafts_noret[i] != drafts[i])
    print(f"[a4gen] C4 applicable={len(appl_idx)}/{len(recs)} "
          f"draft_changed={n_changed}", flush=True)

    # ---- C5: HyDE 检索起草（C1 稿作假设文档，BGE-M3 重检索重建案例段）----
    print("[a4gen] C5 HyDE retrieval drafting...", flush=True)
    from retriever import Retriever, format_cases
    ret = Retriever()  # BGE-M3(cpu) + FAISS 懒加载

    def hyde_retrieve(draft, self_qid):
        emb = ret.model.encode([draft], normalize_embeddings=True).astype("float32")
        sims, idxs = ret.index.search(emb, 12)
        hits, seen = [], set()
        for sim, idx in zip(sims[0].tolist(), idxs[0].tolist()):
            if len(hits) >= ret.topk:
                break
            if sim < ret.sim_min:
                break
            qid = int(ret.meta.iloc[int(idx)]["QuestionId"])
            if qid in seen or qid == self_qid:
                continue
            seen.add(qid)
            hits.append((qid, float(sim)))
        return ret._fetch_cases(hits)

    hyde_users, hyde_case_n = [], []
    for r, d in zip(recs, drafts):
        cases = hyde_retrieve(d, int(r["QuestionId"]))
        hyde_case_n.append(len(cases))
        sec = "\n" + CASES_HEADER + " " + format_cases(cases, case_chars=ret.case_chars)
        hyde_users.append(CASES_RE.sub(lambda m: sec, r["user"]))
    drafts_hyde = run_free(llm, sp, tok, systems, hyde_users,
                           lora["A5"], max_input, "A5-hyde")
    drafts_hyde = [t or "" for t in drafts_hyde]
    n_hyde_chg = sum(1 for a, b in zip(drafts_hyde, drafts) if a and a != b)
    print(f"[a4gen] C5 hyde_cases mean={sum(hyde_case_n)/max(1, len(hyde_case_n)):.2f} "
          f"draft_changed={n_hyde_chg}", flush=True)

    # ---- C2: 学生 A2/A3 文本审查（不改稿）----
    print("[a4gen] C2 text review (student A2/A3)...", flush=True)
    metas = [parse_title_body(r["user"]) for r in recs]
    review_users = [build_review_user(t, b, d) for (t, b), d in zip(metas, drafts)]
    a2_parsed, a2_raws = esp.run_stage(
        llm, sp, tok, "A2", lora["A2"], review_users, max_input, "A2-review")
    a3_users = []
    for ru, p2 in zip(review_users, a2_parsed):
        u = ru
        if p2 is not None and p2.get("examinations") is not None:
            u += "\n\n[A2 Examination Report]\n" + esp.compact(p2["examinations"])
        a3_users.append(u)
    a3_parsed, a3_raws = esp.run_stage(
        llm, sp, tok, "A3", lora["A3"], a3_users, max_input, "A3-review")

    # ---- C3: 静态工具核验（CPU 并行）+ 条件修订 ----
    print("[a4gen] C3 deterministic tool check...", flush=True)
    tool_recs = [None] * len(recs)
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(analyze_payload,
                          {"QuestionId": r["QuestionId"], "user": f"[Candidate A]\n{d}"}): i
                for i, (r, d) in enumerate(zip(recs, drafts))}
        for fut, i in futs.items():
            tool_recs[i] = fut.result()
    verdicts = [tr["candidates"]["A"]["verdict"] for tr in tool_recs]
    n_defect = sum(1 for v in verdicts if v == "static_defect")
    print(f"[a4gen] tool verdicts: static_defect={n_defect} "
          f"checked_clean={verdicts.count('checked_clean')} "
          f"other={len(verdicts) - n_defect - verdicts.count('checked_clean')}", flush=True)

    rev_users, rev_flags = [], []
    for r, d, tr in zip(recs, drafts, tool_recs):
        if tr["candidates"]["A"]["verdict"] == "static_defect":
            rev_users.append(r["user"] + REVISE_INSTR.format(report=render_report(tr)))
            rev_flags.append(True)
        else:
            rev_users.append(None)  # 不修订
            rev_flags.append(False)
    # 仅对触发题跑 A5 第二轮
    trig_idx = [i for i, f in enumerate(rev_flags) if f]
    revised = list(drafts)
    if trig_idx:
        t_systems = [systems[i] for i in trig_idx]
        t_users = [rev_users[i] for i in trig_idx]
        t_out = run_free(llm, sp, tok, t_systems, t_users, lora["A5"],
                         max_input, "A5-revise")
        for i, txt in zip(trig_idx, t_out):
            if txt:
                revised[i] = txt
    n_actual = sum(1 for i in trig_idx if revised[i] != drafts[i])
    print(f"[a4gen] C3 revise triggered={len(trig_idx)} produced={n_actual}", flush=True)

    # ---- 落盘 ----
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for r, (title, body), d, p2, r2, p3, r3, tr, rev, flag, d_nr, appl, d_hy, hcn in zip(
                recs, metas, drafts, a2_parsed, a2_raws, a3_parsed, a3_raws,
                tool_recs, revised, rev_flags, drafts_noret, noret_appl,
                drafts_hyde, hyde_case_n):
            f.write(json.dumps({
                "QuestionId": r["QuestionId"],
                "title": title,
                "body": body,
                "target": r["target"],
                "draft": d,
                "a2": p2.get("examinations", {}).get("A") if p2 else None,
                "a2_raw": r2[:2000],
                "a3": p3.get("critiques", {}).get("A") if p3 else None,
                "a3_raw": r3[:2000],
                "tool_verdict": tr["candidates"]["A"]["verdict"],
                "tool_report": render_report(tr),
                "revised": rev,
                "revised_triggered": flag and rev != d,
                "draft_noret": d_nr,
                "noret_applicable": appl,
                "draft_hyde": d_hy,
                "hyde_case_n": hcn,
            }, ensure_ascii=False) + "\n")
    print(f"[a4gen] wrote {args.out} ({len(recs)} records)", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
