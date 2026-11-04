#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""教师轨迹 -> 4 个 agent 的 SFT 样本（A1画像/A2核验/A3批判/A4仲裁）
- 输入: teacher_payloads.jsonl (QuestionId->user) + teacher_trajectories.jsonl (QuestionId->trajectory)
- 输出: sft_data/{A1..A4}_{train,val}.jsonl, messages 格式, assistant 为紧凑 JSON
- 下游 agent 的输入拼入上游报告（教师强制）；val 按 QuestionId hash 划分 ~4%
"""
import json, os, hashlib, argparse

PAYLOADS = "/root/autodl-tmp/teacher_payloads.jsonl"
TRAJ = "/root/autodl-tmp/teacher_trajectories.jsonl"
OUT_DIR = "/root/autodl-tmp/sft_data"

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


def is_val(qid):
    h = int(hashlib.md5(str(qid).encode()).hexdigest(), 16)
    return h % 100 < 4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    qid2user = {}
    with open(PAYLOADS, encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
                qid2user[int(r["QuestionId"])] = r["user"]
            except Exception:
                continue
    print(f"payloads={len(qid2user)}", flush=True)

    os.makedirs(OUT_DIR, exist_ok=True)
    outs = {}
    for a in ["A1", "A2", "A3", "A4"]:
        for sp in ["train", "val"]:
            outs[(a, sp)] = open(os.path.join(OUT_DIR, f"{a}_{sp}.jsonl"), "w", encoding="utf-8")

    stats = {a: {"train": 0, "val": 0, "skip": 0} for a in SYS}
    n_ok = 0
    with open(TRAJ, encoding="utf-8") as f:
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
            crit = compact(t["critiques"])
            rank = compact({"ranking": t["ranking"], "disputed": bool(t.get("disputed")),
                            "dispute_reason": t.get("dispute_reason", "")})

            samples = {
                "A1": (user, compact({"profile": t["profile"]})),
                "A2": (user + "\n\n[A1 Profile Report]\n" + prof, compact({"examinations": t["examinations"]})),
                "A3": (user + "\n\n[A1 Profile Report]\n" + prof + "\n\n[A2 Examination Report]\n" + exam,
                       compact({"critiques": t["critiques"]})),
                "A4": (user + "\n\n[A1 Profile Report]\n" + prof + "\n\n[A2 Examination Report]\n" + exam
                       + "\n\n[A3 Critique Report]\n" + crit, rank),
            }
            for a, (u_text, a_text) in samples.items():
                rec = {"QuestionId": qid, "messages": [
                    {"role": "system", "content": SYS[a]},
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
