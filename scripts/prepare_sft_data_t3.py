#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""教师轨迹 -> 4 个 agent 的 SFT 样本（A1画像/A2核验/A3批判/A4仲裁）
- 输入: teacher_payloads.jsonl (QuestionId->user) + teacher_trajectories_t3.jsonl (QuestionId->trajectory)
- 输出: sft_data/{A1..A4}_{train,val}.jsonl, messages 格式, assistant 为紧凑 JSON
- 下游 agent 的输入拼入上游报告（教师强制）；val 按 QuestionId hash 划分 ~4%
"""
import json, os, hashlib, argparse

from retriever import shrink_candidates

PAYLOADS = "/root/autodl-tmp/teacher_payloads.jsonl"
TRAJ = "/root/autodl-tmp/teacher_trajectories_t3.jsonl"
OUT_DIR = "/root/autodl-tmp/sft_data_t3"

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
           "Given the question, candidates and the A1/A2/A3 reports, rank candidates by p_best summing to 1.0 "
           "using only the three reports; reason <=12 words each. "
           "CONFIDENCE: if both candidates have defensible points, cap top1 p_best at 0.75. "
           "disputed=true iff top two p_best differ by <0.15. "
           + COMMON +
           'Schema: {"ranking": [{"candidate": "X", "p_best": 0.0, "reason": ""}], '
           '"disputed": false, "dispute_reason": ""}'),
}

# --a4_votes 时使用，文本与 eval_student_pipeline.SYS["A4"] 逐字一致
SYS_A4_VOTES = (
    "You are the A4 Arbiter of a Stack Overflow answer arbitration pipeline. "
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
    '"disputed": false, "dispute_reason": ""}')


def compact(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def build_score_map():
    """AnswerId -> Score，与 eval_student_pipeline.build_score_map 同口径"""
    import pandas as pd
    score_map = {}
    for pq in PARQUETS:
        df = pd.read_parquet(pq, columns=["Id", "Score"])
        for _, row in df.iterrows():
            score_map[int(row["Id"])] = int(row["Score"])
    return score_map


def is_val(qid):
    h = int(hashlib.md5(str(qid).encode()).hexdigest(), 16)
    return h % 100 < 4


def simplify_critiques(critiques):
    """把教师的 6 维评分降为综合评分 + 核心关切
    策略：取 A-F 的平均分四舍五入；concern 取 top_concern（若有）否则找最异常维度的证据
    """
    simple = {}
    for cand, c in critiques.items():
        # 防御：c 可能不是 dict（异常数据）
        if not isinstance(c, dict):
            simple[cand] = {"score": 3, "concern": ""}
            continue
        scores = c.get("scores", {})
        if not isinstance(scores, dict):
            scores = {}
        if scores:
            vals = [v for v in scores.values() if isinstance(v, int) and 1 <= v <= 5]
            overall = round(sum(vals) / len(vals)) if vals else 3
        else:
            overall = 3
        # concern: 优先用 top_concern，否则找分数偏离 3 最远的维度的证据
        concern = c.get("top_concern", "")
        if not isinstance(concern, str):
            concern = ""
        if not concern:
            evidence = c.get("evidence", {})
            if not isinstance(evidence, dict):
                evidence = {}
            max_dev = 0
            for dim, ev in evidence.items():
                s = scores.get(dim, 3)
                if not isinstance(s, int):
                    s = 3
                dev = abs(s - 3)
                if dev > max_dev and isinstance(ev, str) and ev:
                    max_dev = dev
                    concern = ev
        simple[cand] = {"score": max(1, min(5, overall)), "concern": concern[:80]}
    return simple


def route_target_ranking(ranking, vote_scores, v_margin):
    """A4 路由化训练目标：vote_margin>=0.3 时票数 top1 优先。
    合成 ranking: top1=票数最高候选, p_best=max(0.72, 0.55+0.3*margin);
    其余候选沿用教师 ranking 顺序, p_best 剩余均分(保证 top1-top2>=0.15, disputed=false)。
    reason 沿用教师在 ranking 中对该候选的 reason(缺失用 'Community consensus')。
    """
    if not vote_scores:
        return ranking
    sorted_c = sorted(vote_scores.items(), key=lambda x: (-x[1], x[0]))
    vote_top = sorted_c[0][0]
    p_top = max(0.72, 0.55 + 0.3 * min(v_margin, 0.5))
    reason_map = {}
    for it in ranking:
        c = it.get("candidate") or it.get("answer_id")
        if c:
            reason_map[c] = it.get("reason", "")
    rest = [it.get("candidate") or it.get("answer_id")
            for it in ranking if (it.get("candidate") or it.get("answer_id")) and
            (it.get("candidate") or it.get("answer_id")) != vote_top]
    # 教师没覆盖的候选(票数表里有)补到末尾
    for c, _s in sorted_c[1:]:
        if c not in rest:
            rest.append(c)
    if not rest:
        return [{"candidate": vote_top, "p_best": 1.0,
                 "reason": reason_map.get(vote_top, "Community consensus")}]
    share = (1.0 - p_top) / len(rest)
    out = [{"candidate": vote_top, "p_best": round(p_top, 3),
            "reason": reason_map.get(vote_top, "Community consensus")}]
    for c in rest:
        out.append({"candidate": c, "p_best": round(share, 3),
                    "reason": reason_map.get(c, "Community consensus")})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--use_retrieval", action="store_true",
                    help="启用 BGE-M3+FAISS 检索注入到 A2/A3/A4（绝不注入 A1）")
    ap.add_argument("--out_dir", type=str, default=None,
                    help="输出目录，默认 sft_data_t3 或 sft_data_t3_retrieval")
    ap.add_argument("--traj", type=str, default=TRAJ,
                    help="教师轨迹文件，默认 teacher_trajectories_t3.jsonl")
    ap.add_argument("--a4_cand_chars", type=int, default=0,
                    help="A4 覆盖修复：每个候选正文截断字符数，0=不截断")
    ap.add_argument("--a4_ret_topk", type=int, default=0,
                    help="A4 覆盖修复：检索案例保留条数，0=全部")
    ap.add_argument("--a4_ret_chars", type=int, default=0,
                    help="A4 覆盖修复：检索 excerpt 二次截断字符数，0=不截断")
    ap.add_argument("--a4_votes", action="store_true",
                    help="A4 输入末尾追加 [Vote Counts] 票数先验块（与 eval 口径一致）")
    ap.add_argument("--a4_route_target", action="store_true",
                    help="A4 训练目标路由化：vote_margin>=0.3 时目标改为票数 top1 优先的合成 ranking，其余用教师 ranking")
    args = ap.parse_args()

    traj_path = args.traj

    # 输出目录：use_retrieval 时换目录，避免覆盖无检索版本
    out_dir = args.out_dir
    if out_dir is None:
        out_dir = "/root/autodl-tmp/sft_data_t3_retrieval" if args.use_retrieval else OUT_DIR
    print(f"out_dir={out_dir} use_retrieval={args.use_retrieval}", flush=True)

    # 预扫描轨迹：实际会用到的 qid（status ok），只对这些题做检索，避免全量空跑
    used_qids = []
    with open(traj_path, encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except Exception:
                continue
            if r.get("status") == "ok":
                used_qids.append(int(r["QuestionId"]))
    if args.limit:
        # dry-run buffer：部分 qid 会在 payload/trajectory 校验时被跳过
        used_qids = used_qids[:args.limit * 2]
    used_set = set(used_qids)
    print(f"traj_used_qids={len(used_set)}", flush=True)

    qid2user = {}
    qid2cand = {}
    items_for_retrieve = []
    with open(PAYLOADS, encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except Exception:
                continue
            qid = int(r["QuestionId"])
            qid2user[qid] = r["user"]
            qid2cand[qid] = r.get("cand_map", {})
            if qid in used_set:
                items_for_retrieve.append(r)
    print(f"payloads={len(qid2user)} retrieve_targets={len(items_for_retrieve)}", flush=True)

    # 检索器（仅 use_retrieval 时加载，避免无检索版本也加载 BGE-M3）
    retriever = None
    cases_by_qid = {}
    if args.use_retrieval:
        from retriever import Retriever, build_injection_text
        print("[prepare] loading Retriever (BGE-M3 + FAISS)...", flush=True)
        retriever = Retriever()
        # 批量检索（仅预扫描出的目标 qid）
        print(f"[prepare] retrieving cases for {len(items_for_retrieve)} items...", flush=True)
        cases_list = retriever.retrieve_batch(items_for_retrieve)
        for it, cases in zip(items_for_retrieve, cases_list):
            cases_by_qid[int(it["QuestionId"])] = cases
        n_with = sum(1 for c in cases_list if c)
        print(f"[prepare] retrieval done: {n_with}/{len(items_for_retrieve)} with >=1 case", flush=True)
    else:
        build_injection_text = None  # 无检索时不用

    # 票数先验 score map（仅 a4_votes 时构建）
    score_map = build_score_map() if args.a4_votes else None
    if score_map is not None:
        print(f"[prepare] score_map={len(score_map)}", flush=True)

    os.makedirs(out_dir, exist_ok=True)
    outs = {}
    for a in ["A1", "A2", "A3", "A4"]:
        for sp in ["train", "val"]:
            outs[(a, sp)] = open(os.path.join(out_dir, f"{a}_{sp}.jsonl"), "w", encoding="utf-8")

    stats = {a: {"train": 0, "val": 0, "skip": 0} for a in SYS}
    n_ok = 0
    with open(traj_path, encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except Exception:
                continue
            if r.get("status") != "ok":
                continue
            qid = int(r["QuestionId"])
            user = qid2user.get(qid)
            t = r.get("trajectory") or {}
            if not user or not all(k in t for k in ["profile", "examinations", "critiques", "ranking"]):
                continue
            n_ok += 1
            if args.limit and n_ok > args.limit:
                break
            split = "val" if is_val(qid) else "train"

            prof = compact(t["profile"])
            exam = compact(t["examinations"])
            # A3 简化：6维评分降为综合评分 + 核心关切
            crit_simple = simplify_critiques(t["critiques"])
            crit = compact(crit_simple)

            # 检索注入文本（use_retrieval 时取，否则空字符串）；A1 绝不注入
            cases_text = ""
            if args.use_retrieval and qid in cases_by_qid:
                cases_text = build_injection_text(cases_by_qid[qid])
            # A4 覆盖修复：候选正文截断 + 检索块压缩 + 票数先验（均默认关闭）
            a4_raw = shrink_candidates(user, args.a4_cand_chars)
            a4_cases_text = cases_text
            if args.use_retrieval and qid in cases_by_qid:
                a4_cases_text = build_injection_text(
                    cases_by_qid[qid], args.a4_ret_topk, args.a4_ret_chars)
            a4_vote_text = ""
            a4_rank_final = t["ranking"]
            if args.a4_votes:
                vs = {c: score_map.get(int(aid), 0)
                      for c, aid in sorted(qid2cand.get(qid, {}).items())}
                vote_str = ", ".join(f"{c}: {s}" for c, s in vs.items())
                a4_vote_text = "\n\n[Vote Counts]\n" + vote_str
                if args.a4_route_target and vs:
                    sv = sorted(vs.values(), reverse=True)
                    v_margin = (sv[0] - sv[1]) / max(sum(sv), 1) if len(sv) >= 2 else 1.0
                    if v_margin >= 0.3:
                        a4_rank_final = route_target_ranking(t["ranking"], vs, v_margin)
            rank = compact({"ranking": a4_rank_final, "disputed": bool(t.get("disputed")),
                            "dispute_reason": t.get("dispute_reason", "")})
            samples = {
                "A1": (user, compact({"profile": t["profile"]})),
                "A2": (user + "\n\n[A1 Profile Report]\n" + prof + cases_text,
                       compact({"examinations": t["examinations"]})),
                "A3": (user + "\n\n[A1 Profile Report]\n" + prof + "\n\n[A2 Examination Report]\n" + exam + cases_text,
                       compact({"critiques": crit_simple})),
                "A4": (a4_raw + "\n\n[A1 Profile Report]\n" + prof + "\n\n[A2 Examination Report]\n" + exam
                       + "\n\n[A3 Critique Report]\n" + crit + a4_cases_text + a4_vote_text, rank),
            }
            for a, (u_text, a_text) in samples.items():
                sys_text = SYS_A4_VOTES if (a == "A4" and args.a4_votes) else SYS[a]
                rec = {"QuestionId": qid, "messages": [
                    {"role": "system", "content": sys_text},
                    {"role": "user", "content": u_text},
                    {"role": "assistant", "content": a_text},
                ]}
                outs[(a, split)].write(json.dumps(rec, ensure_ascii=False) + "\n")
                stats[a][split] += 1

    for f in outs.values():
        f.close()
    print(f"traj_ok_used={n_ok}")
    for a in SYS:
        print(f"{a}: train={stats[a]['train']} val={stats[a]['val']}")


if __name__ == "__main__":
    main()
