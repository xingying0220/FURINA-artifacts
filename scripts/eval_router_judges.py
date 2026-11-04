#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""router 双实验的 judge 评测（DeepSeek-Flash API，不占 GPU）

--mode e2e       读 unified_router 在 router_e2e_input 上的输出：
                 generate 记录（answer + gold target）-> 盲评 student 稿 + gold 稿
                 （eval_a5_gate 同款 GATE_SYSTEM，1-10 绝对分），配对 Δ + 符号检验
--mode challenge always-generate 对照：每题两问——
                 (a) GATE 盲评生成稿质量分
                 (b) MATCH judge：生成稿是否与 gold 采纳答案传达同一核心修复
                     -> implicit accuracy；与同题 select 成绩（student_cv_full.jsonl
                     join QuestionId）做 2x2 + 不一致对符号检验
"""
import argparse, json, os, statistics, time
from concurrent.futures import ThreadPoolExecutor

from eval_a5_gate import (GATE_SYSTEM, blind_user, load_key,
                          extract_json)
from openai import OpenAI


def title_body_from_gen_user(user):
    """从 unified_router 生成的 A5 user 解析 title/body（与 parse_a5_user 同正则）"""
    import re
    m = re.search(r"Question title: (.*)\nQuestion body: (.*?)\nRetrieved solved cases",
                  user, re.S)
    if not m:
        return "", ""
    return m.group(1), m.group(2)


def trunc(s, n):
    return s if len(s) <= n else s[:n] + f"\n...[truncated, {len(s)-n} more chars]"


MATCH_SYSTEM = (
    "You judge whether a generated answer and the accepted (gold) answer to the same "
    "question convey the same core solution. Rule ONLY on the materials provided. "
    "They MATCH if a reader following either one would solve the problem: same root-cause "
    "fix, or a superset fix that also solves it; different wording, code style or extra "
    "explanations are fine. They do NOT match if the generated answer solves a different "
    "problem, misses the core fix, or its key API/approach would not work for this "
    "question. Be strict about correctness, not about style. "
    "Return exactly one compact JSON object, no fences, no extra text. "
    'Schema: {"match": true, "reason": "<=15 words"}'
)


def match_user(title, body, gold_text, gen_text):
    return (f"Question title: {title}\nQuestion body:\n{trunc(body, 1500)}\n\n"
            f"Accepted (gold) answer:\n{trunc(gold_text, 2200)}\n\n"
            f"Generated answer:\n{trunc(gen_text, 3000)}")


def extract_match(text):
    import re as _re
    s = text.find("{")
    if s < 0:
        return None, "unparseable: " + text[:120]
    try:
        e = text.rindex("}")
        data = json.loads(text[s:e + 1])
        if isinstance(data.get("match"), bool):
            return bool(data["match"]), str(data.get("reason", ""))[:120]
        return None, "no match field"
    except Exception as ex:
        return None, f"parse error: {ex}"


def ask(client, system, user, kind, tries=5):
    """kind='gate' -> (score, pass, reason)；kind='match' -> (bool, None, reason)"""
    delay = 2.0
    last = None
    for _ in range(tries):
        try:
            r = client.chat.completions.create(
                model="deepseek-flash",
                messages=[{"role": "system", "content": system},
                          {"role": "user", "content": user}],
                temperature=0, max_tokens=512,
                extra_body={"thinking": {"type": "disabled"}})
            raw = r.choices[0].message.content
            if kind == "gate":
                data = extract_json(raw)
                if data is not None and isinstance(data.get("score"), (int, float)):
                    return (float(data["score"]), bool(data.get("pass", False)),
                            data.get("reason", ""))
                last = "unparseable: " + raw[:200]
            else:
                ok, why = extract_match(raw)
                if ok is not None:
                    return ok, None, why
                last = why
        except Exception as e:
            last = repr(e)
        time.sleep(delay)
        delay = min(delay * 2, 30)
    print(f"[judge] FAIL after retries: {last}", flush=True)
    return (None, None, last) if kind == "gate" else (None, None, last or "fail")


def load_jsonl(path):
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def sign_p(pos, neg):
    try:
        from scipy.stats import binomtest
        return binomtest(min(pos, neg), pos + neg, 0.5).pvalue
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["e2e", "challenge"], required=True)
    ap.add_argument("--input", required=True, help="unified_router 输出 jsonl")
    ap.add_argument("--payloads", default=None,
                    help="challenge 模式：gen_challenge_input.jsonl（取 gold_cand_text）")
    ap.add_argument("--select_results", default="/root/autodl-tmp/ablation/student_cv_full.jsonl",
                    help="challenge 模式：select 侧逐题结果（join QuestionId 取 correct）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    recs = [r for r in load_jsonl(args.input)
            if r.get("route") == "generate" and r.get("status") == "ok"
            and (r.get("answer") or "").strip()]
    print(f"[judge] mode={args.mode} usable gen records={len(recs)}", flush=True)
    client = OpenAI(api_key=load_key(), base_url="https://api.deepseek.com",
                    timeout=180, max_retries=0)

    if args.mode == "e2e":
        jobs = []
        for r in recs:
            t, b = title_body_from_gen_user(r.get("user") or "")
            if not t and not b:
                print(f"[judge] WARN qid={r['QuestionId']} cannot parse title/body", flush=True)
                continue
            jobs.append((r["QuestionId"], t, b, r["answer"], r["target"]))
        print(f"[judge] e2e jobs={len(jobs)}", flush=True)

        def work(j):
            qid, t, b, ans, gold = j
            sg, _, rg = ask(client, GATE_SYSTEM, blind_user(t, b, ans), "gate")
            so, _, ro = ask(client, GATE_SYSTEM, blind_user(t, b, gold), "gate")
            return qid, sg, so, rg, ro

        rows = []
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            for k, (qid, sg, so, rg, ro) in enumerate(ex.map(work, jobs)):
                rows.append({"QuestionId": qid, "s_gen": sg, "s_gold": so,
                             "reason_gen": rg, "reason_gold": ro})
                if (k + 1) % 10 == 0:
                    print(f"[judge] {k+1}/{len(jobs)}", flush=True)

        with open(args.out, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        sg = [r["s_gen"] for r in rows if r["s_gen"] is not None]
        so = [r["s_gold"] for r in rows if r["s_gold"] is not None]
        both = [(r["s_gen"], r["s_gold"]) for r in rows
                if r["s_gen"] is not None and r["s_gold"] is not None]
        print("\n=== E2E generate-side gate (60 q) ===", flush=True)
        if sg:
            print(f"s_gen : n={len(sg)} mean={statistics.mean(sg):.3f} "
                  f"pass>=6={sum(1 for x in sg if x >= 6)/len(sg):.3f}", flush=True)
        if so:
            print(f"s_gold: n={len(so)} mean={statistics.mean(so):.3f} "
                  f"pass>=6={sum(1 for x in so if x >= 6)/len(so):.3f}", flush=True)
        if both:
            d = [g - s for s, g in both]
            pos, neg = sum(1 for x in d if x > 0), sum(1 for x in d if x < 0)
            p = sign_p(pos, neg)
            print(f"paired(gold-student): meanΔ={statistics.mean(d):+.3f} "
                  f"gold_better={pos} student_better={neg} tie={len(d)-pos-neg}"
                  f"{'' if p is None else f' sign_p={p:.4f}'}", flush=True)
        print("E2E_JUDGE_OK", flush=True)

    else:  # challenge
        assert args.payloads, "--payloads required for challenge mode"
        pay = {r["QuestionId"]: r for r in load_jsonl(args.payloads)}
        sel = {}
        if os.path.exists(args.select_results):
            for r in load_jsonl(args.select_results):
                sel[r["QuestionId"]] = r.get("correct")
        jobs = []
        for r in recs:
            p = pay.get(r["QuestionId"])
            if not p:
                print(f"[judge] WARN qid={r['QuestionId']} not in payloads", flush=True)
                continue
            t = p.get("title") or ""
            b = p.get("body") or ""
            jobs.append((r["QuestionId"], t, b, p["gold_cand_text"], r["answer"]))
        print(f"[judge] challenge jobs={len(jobs)}", flush=True)

        def work(j):
            qid, t, b, gold, ans = j
            m, _, rm = ask(client, MATCH_SYSTEM, match_user(t, b, gold, ans), "match")
            sg, _, rg = ask(client, GATE_SYSTEM, blind_user(t, b, ans), "gate")
            return qid, m, rm, sg, rg

        rows = []
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            for k, (qid, m, rm, sg, rg) in enumerate(ex.map(work, jobs)):
                rows.append({"QuestionId": qid, "gen_match": m, "match_reason": rm,
                             "s_gen": sg, "gate_reason": rg,
                             "select_correct": sel.get(qid)})
                if (k + 1) % 10 == 0:
                    print(f"[judge] {k+1}/{len(jobs)}", flush=True)

        with open(args.out, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        val = [r for r in rows if r["gen_match"] is not None and r["select_correct"] is not None]
        print("\n=== always-generate vs select (challenge, same questions) ===", flush=True)
        if val:
            n = len(val)
            s_acc = sum(1 for r in val if r["select_correct"]) / n
            g_acc = sum(1 for r in val if r["gen_match"]) / n
            both = sum(1 for r in val if r["select_correct"] and r["gen_match"])
            s_only = sum(1 for r in val if r["select_correct"] and not r["gen_match"])
            g_only = sum(1 for r in val if not r["select_correct"] and r["gen_match"])
            none_ = n - both - s_only - g_only
            p = sign_p(s_only, g_only)
            sg = [r["s_gen"] for r in val if r["s_gen"] is not None]
            print(f"n={n}  select_acc={s_acc:.4f}  gen_implicit_acc={g_acc:.4f} "
                  f"delta={g_acc - s_acc:+.4f}", flush=True)
            print(f"2x2: both={both} select_only={s_only} gen_only={g_only} neither={none_}",
                  flush=True)
            if s_only + g_only:
                print(f"discordant: select_right_gen_wrong={s_only} "
                      f"select_wrong_gen_right={g_only}"
                      f"{'' if p is None else f' sign_p={p:.4f}'}", flush=True)
            if sg:
                print(f"gen gate score: mean={statistics.mean(sg):.3f} "
                      f"pass>=6={sum(1 for x in sg if x >= 6)/len(sg):.3f}", flush=True)
            print("cost note: select=4 LLM calls/question (A1-A4); generate=1 call + retrieval",
                  flush=True)
        print("CHAL_JUDGE_OK", flush=True)


if __name__ == "__main__":
    main()
