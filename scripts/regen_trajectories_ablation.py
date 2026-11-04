#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""教师轨迹按消融变体重生成

对每个变体（v1/v2/v3/v4），用变体专属 system prompt + 依赖链重生成教师轨迹。
A1 绝不接检索；A2/A3/A4（当 active 时）注入检索 cases。

变体说明：
  v1 去 A1: A2/A3/A4 重生成（prompt 删 A1 引用，user_text 不含 A1 报告块）
  v2 去 A2: A3/A4 重生成（A1 复用原轨迹；A3 prompt 删 A2 引用）
  v3 去 A3: A4 重生成（A1/A2 复用原轨迹；A4 prompt 删 A3 引用）
  v4 去 A4: 不重生成（A1/A2/A3 复用原轨迹），top1 由 A3 score 聚合计算

教师模型 deepseek-flash，temperature=0
断点续跑：已写入 ok 状态的 qid 跳过
"""
import os, sys, json, time, argparse

# 确保能 import ablation_config
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ablation_config import (
    CONFIG, AGENT_KEY, compact, get_sys, get_deps, get_agents,
    get_retrieval_agents, needs_regen, get_traj_report,
    build_user_text, get_traj_out, compute_v4_ranking,
)

ENV_FILE = "/root/autodl-tmp/.env"
MODEL = "deepseek-flash"
BASE_URL = "https://api.deepseek.com"
MAX_TOKENS = 6144
NO_THINK = {"thinking": {"type": "disabled"}}

PAYLOADS = "/root/autodl-tmp/teacher_payloads.jsonl"
# 默认输入：含检索的完整轨迹（Phase 2 输出）
DEFAULT_IN_TRAJ = "/root/autodl-tmp/teacher_trajectories_t3_retrieval.jsonl"
SKIP_EXIST = True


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
        retry_msgs = messages + [
            {"role": "assistant", "content": raw if finish != "length" else raw[:3000]},
            {"role": "user", "content": "Your previous JSON was incomplete or invalid. Re-output the SAME result as ONE compact JSON object following the schema; no prose, no fences."},
        ]
        raw2, pt2, ct2, _ = chat(client, retry_msgs, max_tokens=6144, tries=3)
        data = extract_json(raw2)
        pt += pt2
        ct += ct2
    tokens[tag] = {"prompt": pt, "completion": ct}
    return data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=list(CONFIG.keys()),
                    help="消融变体: full|v1|v2|v3|v4")
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 题，0=全部")
    ap.add_argument("--in_traj", type=str, default=DEFAULT_IN_TRAJ,
                    help="输入轨迹文件（默认含检索的完整轨迹）")
    ap.add_argument("--out", type=str, default=None,
                    help="输出文件，默认由 variant + tag + retrieval 自动推导")
    ap.add_argument("--tag", type=str, default="t3",
                    help="轨迹版本 tag（t3 或空串）")
    ap.add_argument("--use_retrieval", action="store_true", default=True,
                    help="注入检索 cases 到 A2/A3/A4（默认 True）")
    ap.add_argument("--no_retrieval", dest="use_retrieval", action="store_false",
                    help="不注入检索 cases")
    args = ap.parse_args()

    variant = args.variant
    out_file = args.out or get_traj_out(variant, args.tag, args.use_retrieval)
    regen_list = needs_regen(variant)
    active_agents = get_agents(variant)
    retrieval_agents = get_retrieval_agents(variant)

    print(f"[regen] variant={variant} regen={regen_list} active={active_agents}", flush=True)
    print(f"[regen] out={out_file} use_retrieval={args.use_retrieval}", flush=True)

    # V4 无需 API 调用，直接从输入轨迹计算 A3 score 聚合
    if not regen_list:
        print(f"[regen] {variant}: no agents to regenerate, computing ranking from existing reports", flush=True)

    # 加载 payloads（QuestionId -> item）
    qid2item = {}
    with open(PAYLOADS, encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
                qid2item[int(r["QuestionId"])] = r
            except Exception:
                continue
    print(f"payloads={len(qid2item)}", flush=True)

    # 加载检索器（仅 use_retrieval 时）
    retriever = None
    build_injection_text_fn = None
    if args.use_retrieval:
        from retriever import Retriever, build_injection_text
        print("[regen] loading Retriever (BGE-M3 + FAISS)...", flush=True)
        retriever = Retriever()
        build_injection_text_fn = build_injection_text

    # 断点续跑
    done_qids = set()
    if SKIP_EXIST and os.path.exists(out_file):
        with open(out_file, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                    if r.get("status") == "ok":
                        done_qids.add(int(r["QuestionId"]))
                except Exception:
                    pass
        print(f"[regen] resume: {len(done_qids)} already done", flush=True)

    out_f = open(out_file, "a", encoding="utf-8")

    # 初始化 API client（仅需要 API 调用时）
    client = None
    if regen_list:
        from openai import OpenAI
        client = OpenAI(api_key=load_key(), base_url=BASE_URL, timeout=180, max_retries=0)

    n_in = 0
    n_ok = 0
    n_skip = 0
    t_start = time.time()

    with open(args.in_traj, encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except Exception:
                continue
            if r.get("status") != "ok":
                continue
            n_in += 1
            if args.limit and n_in > args.limit:
                break

            qid = int(r["QuestionId"])
            if qid in done_qids:
                n_skip += 1
                continue

            t = r.get("trajectory") or {}
            user_item = qid2item.get(qid)
            if not user_item:
                continue
            user_text = user_item["user"]
            gold = r.get("gold_letter")

            # 检索 cases（use_retrieval 时）
            cases_text = ""
            cases = []
            if args.use_retrieval:
                try:
                    cases = retriever.retrieve(user_item)
                except Exception as e:
                    print(f"[regen] Q{qid} retrieve failed: {e}", flush=True)
                    cases = []
                cases_text = build_injection_text_fn(cases) if cases else ""

            tokens = {}
            try:
                # 收集已有报告（从输入轨迹中复用不需要重生的 agent）
                reports = {}
                for agent in active_agents:
                    if agent not in regen_list:
                        reports[agent] = get_traj_report(t, agent)

                # 按执行顺序重生成需要重生的 agent
                for agent in regen_list:
                    deps = get_deps(variant, agent)
                    # 从已有报告构建 user_text
                    agent_reports = {}
                    all_ok = True
                    for dep in deps:
                        rep = reports.get(dep)
                        if rep is None:
                            all_ok = False
                            break
                        agent_reports[dep] = rep
                    if not all_ok:
                        raise RuntimeError(f"V{variant} {agent}: missing dep reports for Q{qid}")

                    # 拼接 cases_text（仅当 agent 接检索时）
                    ct = cases_text if agent in retrieval_agents else ""
                    a_user = build_user_text(user_text, deps, agent_reports, ct)
                    a_sys = get_sys(variant, agent)

                    a_data = robust_call(client, [
                        {"role": "system", "content": a_sys},
                        {"role": "user", "content": a_user},
                    ], agent.lower(), tokens)

                    # 校验输出
                    key = AGENT_KEY[agent]
                    if a_data is None or key not in a_data:
                        raise RuntimeError(f"V{variant} {agent} failed Q{qid}: missing {key}")

                    reports[agent] = a_data[key]

                # 计算 top1
                if "A4" in active_agents:
                    ranking = reports.get("A4") or []
                    top = ranking[0].get("candidate") if ranking else None
                elif "A3" in active_agents:
                    # V4: A3 score 聚合
                    a3_parsed = {"critiques": reports.get("A3")}
                    scored = compute_v4_ranking(a3_parsed)
                    top = scored[0][0] if scored else None
                else:
                    top = None

                correct = (top == gold)

                # 组装新 trajectory
                new_traj = {}
                for agent in active_agents:
                    new_traj[AGENT_KEY[agent]] = reports[agent]
                if "A4" in active_agents:
                    new_traj["disputed"] = False  # 从 A4 输出提取，若有
                    new_traj["dispute_reason"] = ""

                new_rec = dict(r)
                new_rec["trajectory"] = new_traj
                new_rec["retrieved_cases"] = cases
                new_rec["teacher_top_letter"] = top
                new_rec["gold_agreement"] = correct
                new_rec["variant"] = variant
                new_rec["regen_model"] = MODEL
                new_rec["tokens"] = tokens
                out_f.write(json.dumps(new_rec, ensure_ascii=False) + "\n")
                out_f.flush()
                n_ok += 1
                done_qids.add(qid)
                tp = sum(v["prompt"] for v in tokens.values())
                tc = sum(v["completion"] for v in tokens.values())
                rate = n_ok / max(1, time.time() - t_start) * 3600
                print(f"[regen] Q{qid} ok: top={top} gold={gold} {'✓' if correct else '✗'} "
                      f"cases={len(cases)} pt={tp} ct={tc} rate={rate:.1f}/h done={n_ok}/{n_in}", flush=True)

            except Exception as e:
                print(f"[regen] Q{qid} FAILED: {e}", flush=True)
                err_rec = {"status": "error", "QuestionId": qid, "variant": variant, "error": str(e)[:200]}
                out_f.write(json.dumps(err_rec, ensure_ascii=False) + "\n")
                out_f.flush()

    out_f.close()
    elapsed = time.time() - t_start
    print(f"[regen] DONE in {elapsed:.0f}s: in={n_in} ok={n_ok} skip={n_skip}", flush=True)


if __name__ == "__main__":
    main()
