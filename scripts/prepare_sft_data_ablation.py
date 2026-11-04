#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""按消融变体生成 SFT 数据

输入: 变体专属教师轨迹（regen_trajectories_ablation.py 输出）
输出: 每个需重训 agent 的 train/val SFT 样本

核心：user_text 拼接规则与变体依赖链一致，system prompt 与实际输入一致。
  v1: A2=user+cases, A3=user+A2+cases, A4=user+A2+A3+cases（无 A1 块）
  v2: A3=user+A1+cases, A4=user+A1+A3+cases（无 A2 块）
  v3: A4=user+A1+A2+cases（无 A3 块）
  v4: 无需训练（needs_regen=[]），脚本直接退出

val 划分：QuestionId md5 hash % 100 < 4（与 prepare_sft_data_t3.py 一致）
"""
import os, sys, json, hashlib, argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ablation_config import (
    CONFIG, AGENT_KEY, compact, get_sys, get_deps,
    needs_regen, get_traj_report, build_user_text, get_sft_dir,
)

PAYLOADS = "/root/autodl-tmp/teacher_payloads.jsonl"


def is_val(qid):
    h = int(hashlib.md5(str(qid).encode()).hexdigest(), 16)
    return h % 100 < 4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=list(CONFIG.keys()),
                    help="消融变体: full|v1|v2|v3|v4")
    ap.add_argument("--tag", type=str, default="t3",
                    help="轨迹版本 tag（t3 或空串）")
    ap.add_argument("--use_retrieval", action="store_true", default=True,
                    help="SFT 样本含检索 cases（默认 True）")
    ap.add_argument("--no_retrieval", dest="use_retrieval", action="store_false",
                    help="SFT 样本不含检索 cases")
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 题，0=全部")
    ap.add_argument("--in_traj", type=str, default=None,
                    help="输入轨迹文件，默认由 variant+tag+retrieval 自动推导")
    ap.add_argument("--out_dir", type=str, default=None,
                    help="输出目录，默认由 variant+tag+retrieval 自动推导")
    args = ap.parse_args()

    variant = args.variant
    regen_list = needs_regen(variant)

    if not regen_list:
        print(f"[prepare] variant={variant}: no agents to train (needs_regen=[]), exiting", flush=True)
        return

    # 输入轨迹
    from ablation_config import get_traj_out
    in_traj = args.in_traj or get_traj_out(variant, args.tag, args.use_retrieval)
    out_dir = args.out_dir or get_sft_dir(variant, args.tag, args.use_retrieval)

    print(f"[prepare] variant={variant} regen={regen_list}", flush=True)
    print(f"[prepare] in_traj={in_traj}", flush=True)
    print(f"[prepare] out_dir={out_dir} use_retrieval={args.use_retrieval}", flush=True)

    # 加载 payloads
    qid2user = {}
    with open(PAYLOADS, encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
                qid2user[int(r["QuestionId"])] = r["user"]
            except Exception:
                continue
    print(f"payloads={len(qid2user)}", flush=True)

    # 加载检索器（仅 use_retrieval 时）
    retriever = None
    build_injection_text_fn = None
    cases_by_qid = {}
    if args.use_retrieval:
        from retriever import Retriever, build_injection_text
        print("[prepare] loading Retriever (BGE-M3 + FAISS)...", flush=True)
        retriever = Retriever()
        build_injection_text_fn = build_injection_text
        # 批量检索所有 payload
        items_for_retrieve = []
        with open(PAYLOADS, encoding="utf-8") as f:
            for line in f:
                try:
                    items_for_retrieve.append(json.loads(line))
                except Exception:
                    continue
        print(f"[prepare] retrieving cases for {len(items_for_retrieve)} items...", flush=True)
        cases_list = retriever.retrieve_batch(items_for_retrieve)
        for it, cases in zip(items_for_retrieve, cases_list):
            cases_by_qid[int(it["QuestionId"])] = cases
        n_with = sum(1 for c in cases_list if c)
        print(f"[prepare] retrieval done: {n_with}/{len(items_for_retrieve)} with >=1 case", flush=True)

    os.makedirs(out_dir, exist_ok=True)
    outs = {}
    for a in regen_list:
        for sp in ["train", "val"]:
            outs[(a, sp)] = open(os.path.join(out_dir, f"{a}_{sp}.jsonl"), "w", encoding="utf-8")

    stats = {a: {"train": 0, "val": 0} for a in regen_list}
    n_ok = 0

    with open(in_traj, encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except Exception:
                continue
            if r.get("status") != "ok":
                continue
            qid = int(r["QuestionId"])
            user = qid2user.get(qid)
            if not user:
                continue
            t = r.get("trajectory") or {}
            # 校验所有 active agent 的报告都在
            if not all(AGENT_KEY[a] in t for a in CONFIG[variant]["agents"]):
                continue
            n_ok += 1
            if args.limit and n_ok > args.limit:
                break
            split = "val" if is_val(qid) else "train"

            # 检索 cases_text
            cases_text = ""
            if args.use_retrieval and qid in cases_by_qid:
                cases_text = build_injection_text_fn(cases_by_qid[qid])

            # 从 trajectory 提取所有 active agent 的报告
            reports = {}
            for a in CONFIG[variant]["agents"]:
                reports[a] = get_traj_report(t, a)

            # 为每个需重训的 agent 生成 SFT 样本
            for agent in regen_list:
                deps = get_deps(variant, agent)
                # 从 reports 提取 deps 的报告
                agent_reports = {dep: reports[dep] for dep in deps if reports.get(dep) is not None}
                # 拼接 user_text（仅当 agent 接检索时加 cases_text）
                ct = cases_text if agent in CONFIG[variant]["retrieval_agents"] else ""
                u_text = build_user_text(user, deps, agent_reports, ct)
                # assistant = compact(report)
                a_text = compact(reports[agent])
                rec = {"QuestionId": qid, "messages": [
                    {"role": "system", "content": get_sys(variant, agent)},
                    {"role": "user", "content": u_text},
                    {"role": "assistant", "content": a_text},
                ]}
                outs[(agent, split)].write(json.dumps(rec, ensure_ascii=False) + "\n")
                stats[agent][split] += 1

    for f in outs.values():
        f.close()
    print(f"traj_ok_used={n_ok}")
    for a in regen_list:
        print(f"{a}: train={stats[a]['train']} val={stats[a]['val']}")


if __name__ == "__main__":
    main()
