#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""challenge 扩样 450 题构造（纯 CPU）：从 cv_payloads 抽样，去 cand_map 强制走 generate 线。

与 build_router_eval_payloads.py 的 90 题 pilot 同协议：
- 排除 e2e select-150（seed 42），seed 43 抽 450
- 保留 title/tags/body/gold_letter/votes/gold_cand_text，去 cand_map
- select 侧成绩直接 join ablation/student_cv_full.jsonl（无需重跑）

功效：pilot 比例 (21 vs 15) 外推 n=450 -> discordant ~105 vs ~75，sign p≈0.025。
"""
import json, random, re

CV_PAYLOADS = "/root/autodl-tmp/cv_payloads.jsonl"
OUT = "/root/autodl-tmp/gen_challenge450_input.jsonl"
N_SELECT_E2E = 150
N_CHAL = 450

RE_TITLE = re.compile(r"Title: (.*)\n")
RE_TAGS = re.compile(r"Tags: (.*)\n")
RE_BODY = re.compile(r"Question body:\n(.*?)\n\nCandidates", re.S)


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def gold_cand_text(user, gold_letter):
    m = re.search(r"\[Candidate %s\]\n(.*?)(?=\n\n\[Candidate |\Z)" % gold_letter,
                  user, re.S)
    return m.group(1).strip() if m else ""


def main():
    cv = load_jsonl(CV_PAYLOADS)
    print(f"[bld450] cv={len(cv)}", flush=True)

    sel_idx = set(random.Random(42).sample(range(len(cv)), N_SELECT_E2E))
    rest = [cv[i] for i in range(len(cv)) if i not in sel_idx]
    chal_pool = random.Random(43).sample(rest, N_CHAL)

    chal = []
    for r in chal_pool:
        user = r["user"]
        t = RE_TITLE.search(user)
        g = RE_TAGS.search(user)
        b = RE_BODY.search(user)
        gold_t = gold_cand_text(user, r["gold_letter"])
        assert gold_t, f"gold cand text empty qid={r['QuestionId']}"
        chal.append({
            "QuestionId": r["QuestionId"],
            "title": t.group(1) if t else "",
            "tags": g.group(1) if g else "",
            "body": b.group(1) if b else "",
            "gold_letter": r["gold_letter"],
            "votes": r.get("votes") or {},
            "user": user,
            "gold_cand_text": gold_t,
        })

    q_sel = {cv[i]["QuestionId"] for i in sel_idx}
    q_chal = {r["QuestionId"] for r in chal}
    assert len(q_chal) == N_CHAL, "qid dup in sample"
    assert not (q_sel & q_chal), "overlap with e2e select-150"

    with open(OUT, "w", encoding="utf-8") as f:
        for r in chal:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    tied = sum(1 for r in chal
               if (lambda vs: max(vs) > 0 and vs.count(max(vs)) > 1)(list(r["votes"].values())))
    print(f"[bld450] -> {OUT}: n={len(chal)} votes-tied={tied} "
          f"gold_dist={sorted(set(r['gold_letter'] for r in chal))}", flush=True)
    print("[bld450] BUILD_OK", flush=True)


if __name__ == "__main__":
    main()
