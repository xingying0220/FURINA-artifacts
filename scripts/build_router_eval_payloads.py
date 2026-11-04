#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""router 端到端评测 payload 构造（纯 CPU，随时可跑）

三个产物：
1. router_e2e_input.jsonl  混合 150 select（cv_payloads 抽样，与 CV full 0.7442 同口径
   直接可比）+ 60 generate（A5_val 预烘焙 user 复用，含 gold target 可闸门锚定）
2. gen_challenge_input.jsonl  另抽 90 条带候选题（与 select150 不相交）：
   保留 title/tags/body/gold_letter/votes/gold_cand_text，去掉 cand_map ->
   unified_router 会 classify 为 generate -> A5 生成器"假装无答案"生成，
   之后由 eval_router_judges.py 判 implicit accuracy 与 select 逐题对照

确定性抽样：seed 42 / 43，qid 断言不相交（防 router 断点续跑 qid 撞车）。
"""
import json, random, re, argparse

CV_PAYLOADS = "/root/autodl-tmp/cv_payloads.jsonl"
A5_VAL = "/root/autodl-tmp/sft_data_a5/A5_val.jsonl"
OUT_E2E = "/root/autodl-tmp/router_e2e_input.jsonl"
OUT_CHAL = "/root/autodl-tmp/gen_challenge_input.jsonl"

N_SELECT = 150
N_GEN = 60
N_CHAL = 90

RE_TITLE = re.compile(r"Title: (.*)\n")
RE_TAGS = re.compile(r"Tags: (.*)\n")
RE_BODY = re.compile(r"Question body:\n(.*?)\n\nCandidates", re.S)


def load_jsonl(path):
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def gold_cand_text(user, gold_letter):
    m = re.search(r"\[Candidate %s\]\n(.*?)(?=\n\n\[Candidate |\Z)" % gold_letter,
                  user, re.S)
    return m.group(1).strip() if m else ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cv_payloads", default=CV_PAYLOADS)
    ap.add_argument("--a5_val", default=A5_VAL)
    ap.add_argument("--out_e2e", default=OUT_E2E)
    ap.add_argument("--out_chal", default=OUT_CHAL)
    args = ap.parse_args()

    cv = load_jsonl(args.cv_payloads)
    a5 = load_jsonl(args.a5_val)
    print(f"[bld] cv={len(cv)} a5_val={len(a5)}", flush=True)

    # ---- 1. select 150（保留完整 payload：user/cand_map/gold_letter/votes）----
    sel_idx = set(random.Random(42).sample(range(len(cv)), N_SELECT))
    sel = [cv[i] for i in sorted(sel_idx)]

    # ---- 2. challenge 90（剩余里抽；去 cand_map 使 router 走 generate 线）----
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
            "user": user,              # 仅存档，router 不读它（无 cand_map 即走 generate）
            "gold_cand_text": gold_t,
        })

    # ---- 3. generate 60（A5_val baked user + gold target）----
    gen = random.Random(42).sample(a5, N_GEN)
    gen = [{"QuestionId": r["QuestionId"], "user": r["user"], "target": r["target"]}
           for r in gen]

    # ---- qid 断言不相交 ----
    q_sel = {r["QuestionId"] for r in sel}
    q_chal = {r["QuestionId"] for r in chal}
    q_gen = {r["QuestionId"] for r in gen}
    assert not (q_sel & q_chal), "select/challenge qid overlap"
    assert not (q_sel & q_gen) and not (q_chal & q_gen), "cv/a5 qid collision"

    with open(args.out_e2e, "w", encoding="utf-8") as f:
        for r in sel + gen:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(args.out_chal, "w", encoding="utf-8") as f:
        for r in chal:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    tied = sum(1 for r in chal
               if (lambda vs: max(vs) > 0 and vs.count(max(vs)) > 1)(list(r["votes"].values())))
    print(f"[bld] e2e -> {args.out_e2e}: select={len(sel)} generate={len(gen)}", flush=True)
    print(f"[bld] challenge -> {args.out_chal}: n={len(chal)} "
          f"(votes-tied={tied}, gold_letter_dist="
          f"{sorted(set(r['gold_letter'] for r in chal))})", flush=True)
    print("[bld] BUILD_OK", flush=True)


if __name__ == "__main__":
    main()
