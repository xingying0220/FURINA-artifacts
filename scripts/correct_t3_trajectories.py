#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""T3 数据：用金标修正教师 A4 排序
- 教师正确 (gold_agreement=true)：原样保留
- 教师错误：调 deepseek-flash 仅重生成 A4 ranking（告知 gold_letter，STaR/rationalization 式）
  · 失败时机械兜底（gold 置顶，余量均分）
- 输出: teacher_trajectories_t3.jsonl（顶层结构与 teacher_trajectories.jsonl 一致）
断点续跑：跳过输出文件中已有的 qid
"""
import os, json, time, argparse
from concurrent.futures import ThreadPoolExecutor
from openai import OpenAI

MODEL = "deepseek-flash"
BASE_URL = "https://api.deepseek.com"
ENV_FILE = "/root/autodl-tmp/.env"
TRAJ = "/root/autodl-tmp/teacher_trajectories.jsonl"
OUT = "/root/autodl-tmp/teacher_trajectories_t3.jsonl"
MAX_TOKENS = 1024
NO_THINK = {"thinking": {"type": "disabled"}}

A4_SYS = (
    "You are the A4 Arbiter of a Stack Overflow answer arbitration pipeline. "
    "Given the question, candidates and the A1/A2/A3 reports, rank candidates by p_best summing to 1.0 "
    "using only the three reports; reason <=12 words each. disputed=true iff top two p_best differ by <0.15. "
    "HARD RULES: votes, posting time, answer order and answer length are never evidence; "
    "do not invent APIs, versions or behaviors not stated in the input. Be extremely terse. "
    'Return exactly one compact JSON object, no fences. Schema: {"ranking": '
    '[{"candidate": "X", "p_best": 0.0, "reason": ""}], "disputed": false, "dispute_reason": ""}'
)

CORRECT_DIRECTIVE = (
    "\n\n[GOLD FACT] The question asker's accepted (technically correct for this task) answer is "
    "candidate {gold}. Produce the A4 JSON with the ranking CONSISTENT WITH THIS FACT: candidate {gold} "
    "must rank first. Do not contradict concrete facts in the reports; you may re-weigh their importance. "
    "The valid candidate set is EXACTLY: {valid}. Output ONLY these candidates, one entry each, no others - "
    "inventing additional candidate letters is forbidden. p_best must sum to 1.0."
)

REPAIR_BASE = ("Output one compact JSON only, candidate ")
REPAIR_TAIL = (" first, all candidates present, p_best summing to 1.0. "
               "Schema: ranking list of candidate/p_best/reason, disputed flag.")


def load_key():
    with open(ENV_FILE) as f:
        for line in f:
            if line.startswith("DEEPSEEK_API_KEY="):
                return line.strip().split("=", 1)[1]
    raise SystemExit("DEEPSEEK_API_KEY missing")


def extract_json(text):
    s = text.find("{")
    if s < 0:
        return None
    depth = 0
    in_str = esc = False
    for i in range(s, len(text)):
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
                        return json.loads(text[s:i + 1])
                    except Exception:
                        return None
    return None


def mechanical_fix(rec):
    letters = list((rec.get("candidate_map") or {}).keys())
    gold = rec["gold_letter"]
    others = [x for x in letters if x != gold]
    k = len(others)
    top = 0.6
    rest = round((1.0 - top) / max(k, 1), 2)
    ranking = [{"candidate": gold, "p_best": top, "reason": "accepted answer; gold-corrected"}]
    for o in others:
        ranking.append({"candidate": o, "p_best": rest, "reason": "gold-corrected reweighing"})
    # fix sum rounding on last item
    s = sum(r["p_best"] for r in ranking)
    if abs(s - 1.0) > 1e-9:
        ranking[-1]["p_best"] = round(ranking[-1]["p_best"] + (1.0 - s), 2)
    margin = ranking[0]["p_best"] - ranking[1]["p_best"]
    return {"ranking": ranking, "disputed": bool(margin < 0.15), "dispute_reason": "mechanical gold correction"}


def call_correct(client, rec):
    t = rec["trajectory"]
    letters = sorted((rec.get("candidate_map") or {}).keys())
    # rebuild the A4 user view compactly: reports only (the model originally saw user text too,
    # but correction is a reweighing task over the three reports)
    user_msg = (
        "[A1 Profile Report] " + json.dumps(t["profile"], ensure_ascii=False, separators=(",", ":"))
        + "\n[A2 Examination Report] " + json.dumps(t["examinations"], ensure_ascii=False, separators=(",", ":"))
        + "\n[A3 Critique Report] " + json.dumps(t["critiques"], ensure_ascii=False, separators=(",", ":"))
        + CORRECT_DIRECTIVE.format(gold=rec["gold_letter"], valid=", ".join(letters))
    )
    lset = set(letters)
    for attempt in range(3):
        try:
            resp = client.chat.completions.create(
                model=MODEL,
                messages=[{"role": "system", "content": A4_SYS},
                          {"role": "user", "content": user_msg if attempt == 0
                           else user_msg + "\n" + REPAIR_BASE + rec["gold_letter"]
                           + REPAIR_TAIL + " Valid candidates: " + ", ".join(letters) + " only."}],
                temperature=0,
                max_tokens=MAX_TOKENS,
                extra_body=NO_THINK,
            )
        except Exception as e:
            time.sleep(1.5 * (attempt + 1))
            if attempt == 2:
                raise
            continue
        obj = extract_json(resp.choices[0].message.content or "")
        if not obj or "ranking" not in obj:
            continue
        rk = obj["ranking"]
        # tolerant extraction: drop hallucinated candidate letters, dedupe keeping first
        cleaned, seen = [], set()
        for r in rk:
            c = r.get("candidate")
            if c in lset and c not in seen and isinstance(r.get("p_best"), (int, float)):
                cleaned.append(r)
                seen.add(c)
        if seen != lset:
            continue
        total = sum(r["p_best"] for r in cleaned)
        if total <= 0 or abs(total - 1.0) > 0.05:
            continue
        # renormalize to exact 1.0 (rounding/small-bias correction)
        for r in cleaned:
            r["p_best"] = round(r["p_best"] / total, 2)
        # fix any rounding residual on the top entry
        resid = round(1.0 - sum(r["p_best"] for r in cleaned), 2)
        cleaned.sort(key=lambda r: -r["p_best"])
        if cleaned[0]["candidate"] != rec["gold_letter"]:
            continue
        cleaned[0]["p_best"] = round(cleaned[0]["p_best"] + resid, 2)
        margin = cleaned[0]["p_best"] - cleaned[1]["p_best"]
        return {"ranking": cleaned, "disputed": bool(margin < 0.15),
                "dispute_reason": obj.get("dispute_reason", "")}, "api"
    fixed = mechanical_fix(rec)
    return fixed, "mech"


def gen_one(client, rec):
    if rec.get("gold_agreement") is True:
        return rec, "keep"
    fixed, how = call_correct(client, rec)
    t = dict(rec["trajectory"])
    t["ranking"] = fixed["ranking"]
    t["disputed"] = fixed["disputed"]
    t["dispute_reason"] = fixed.get("dispute_reason", "")
    out = dict(rec)
    out["trajectory"] = t
    out["t3_fix"] = how
    return out, how


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    skip = set()
    if os.path.exists(OUT):
        with open(OUT) as f:
            for line in f:
                try:
                    skip.add(int(json.loads(line)["QuestionId"]))
                except Exception:
                    pass
    print(f"resume skip={len(skip)}", flush=True)

    todo = []
    with open(TRAJ) as f:
        for line in f:
            try:
                r = json.loads(line)
            except Exception:
                continue
            if r.get("status") != "ok" or "trajectory" not in r:
                continue
            qid = int(r["QuestionId"])
            if qid in skip:
                continue
            todo.append(r)
    print(f"todo={len(todo)}", flush=True)

    client = OpenAI(api_key=load_key(), base_url=BASE_URL)
    counts = {"keep": 0, "api": 0, "mech": 0}
    t0 = time.time()
    done = 0

    with open(OUT, "a", encoding="utf-8") as out_f, ThreadPoolExecutor(args.workers) as ex:
        futs = []
        for rec in todo:
            if args.limit and len(futs) >= args.limit:
                break
            futs.append(ex.submit(gen_one, client, rec))
        for fut in futs:
            try:
                out_rec, how = fut.result()
                out_f.write(json.dumps(out_rec, ensure_ascii=False) + "\n")
                counts[how] += 1
            except Exception as e:
                out_f.write(json.dumps({"status": "t3_error", "error": f"{type(e).__name__}: {e}"},
                                       ensure_ascii=False) + "\n")
                counts["mech"] += 0
            done += 1
            if done % 200 == 0:
                out_f.flush()
                print(f"[t3] {done}/{len(futs)} keep={counts['keep']} api={counts['api']} "
                      f"mech={counts['mech']} elapsed={(time.time()-t0)/60:.1f}min", flush=True)
        out_f.flush()
    print(f"[t3] FINISHED {done} keep={counts['keep']} api={counts['api']} mech={counts['mech']} "
          f"-> {OUT}", flush=True)


if __name__ == "__main__":
    main()
