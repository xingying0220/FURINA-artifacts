#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""C2 格式对照：用中性自然语言呈现审查报告，重跑质量闸门（deepseek-flash）。

原格式（gates_expand300.jsonl 的 s2_reports）：
    A2 verification of the candidate: {...raw json...}
    A3 critique of the candidate: {...raw json...}
中性格式（本脚本）：
    --- Review notes on this answer ---
    - Code claims: ...
    - Points left open: ...
    - Version note: ...
    - Reviewer rating: N/10, main concern: ...

同一份草稿、同一个 judge、同一个 system prompt，唯一差异是报告的呈现方式，
因此两者的差值 = 格式伪影的大小。

用法: python eval_neutral_notes.py --workers 8
输出: a4gen/gates_neutral300.jsonl, a4gen/neutral_notes_report.json
"""
import json, os, time, argparse, statistics, random
from concurrent.futures import ThreadPoolExecutor

from openai import OpenAI

BASE = "/root/autodl-tmp"
RECORDS = f"{BASE}/a4gen/records_expand300.jsonl"
GATES = f"{BASE}/a4gen/gates_expand300.jsonl"
OUT = f"{BASE}/a4gen/gates_neutral300.jsonl"
REPORT = f"{BASE}/a4gen/neutral_notes_report.json"
MODEL = "deepseek-flash"
BASE_URL = "https://api.deepseek.com"
NO_THINK = {"thinking": {"type": "disabled"}}

GATE_SYSTEM = (
    "You are the single-round quality gate for a generated answer to a zero-answer question. "
    "Rule ONLY on the materials provided. Be terse; this is machine-reading data. "
    "Return exactly one compact JSON object, no fences, no extra text. Schema:\n"
    '{"score": 7, "pass": true, "blockers": [], "reason": "<=20 words"}\n'
    'score = absolute answer quality 1-10; "pass" must be false when score<6 or when a '
    'provided verification marks the code as fail; blockers: at most 3 items, each <=12 words.'
)

CV_TEXT = {
    "pass": "the code-related claims were checked and no problem was found",
    "fail": "the code-related claims were checked and a problem was found",
    "unverifiable": "the code-related claims could not be checked from the question alone",
}


def load_key():
    for line in open(f"{BASE}/.env"):
        if line.startswith("DEEPSEEK_API_KEY="):
            return line.strip().split("=", 1)[1]
    raise SystemExit("DEEPSEEK_API_KEY missing")


def trunc(s, n):
    return s if len(s) <= n else s[:n] + f"\n...[truncated, {len(s)-n} more chars]"


def render(a2, a3):
    a2, a3 = a2 or {}, a3 or {}
    out = ["--- Review notes on this answer ---"]
    cv = str(a2.get("code_verifiable", "")).lower()
    if cv:
        out.append("- Code claims: " + CV_TEXT.get(cv, cv.replace("_", " ")))
    issues = [i for i in (a2.get("issues") or []) if str(i).strip()]
    if issues:
        out.append("- Points left open: " + "; ".join(str(i) for i in issues[:3]))
    vc = str(a2.get("version_consistency") or "").strip()
    if vc:
        out.append("- Version note: " + vc)
    score = a3.get("score")
    concern = str(a3.get("concern") or "").strip()
    if concern and concern.lower() not in ("none", "no", ""):
        out.append(f"- Reviewer rating: {score}/10, main concern: {concern}")
    elif score is not None:
        out.append(f"- Reviewer rating: {score}/10, no major concern")
    return "\n".join(out)


def neutral_user(rec):
    return (f"Question title: {rec['title']}\nQuestion body:\n{trunc(rec['body'], 1500)}\n\n"
            f"Candidate answer:\n{trunc(rec['draft'], 3000)}\n\n"
            f"{render(rec.get('a2'), rec.get('a3'))}")


def extract_json(text):
    if not text:
        return None
    i, j = text.find("{"), text.rfind("}")
    if i < 0 or j <= i:
        return None
    try:
        return json.loads(text[i:j + 1])
    except Exception:
        return None


def score_once(client, user, tries=5):
    delay = 2.0
    last = None
    for _ in range(tries):
        try:
            r = client.chat.completions.create(
                model=MODEL,
                messages=[{"role": "system", "content": GATE_SYSTEM},
                          {"role": "user", "content": user}],
                temperature=0, max_tokens=512, extra_body=NO_THINK)
            d = extract_json(r.choices[0].message.content)
            if d is not None and isinstance(d.get("score"), (int, float)):
                return float(d["score"]), bool(d.get("pass", False)), d.get("reason", "")
            last = "unparseable"
        except Exception as e:
            last = repr(e)
        time.sleep(delay)
        delay = min(delay * 2, 30)
    print(f"[neutral] FAIL: {last}", flush=True)
    return None, None, last


def paired(recs, ga, gb, label):
    xs = [(a, b) for a, b in ((r.get(ga), r.get(gb)) for r in recs)
          if isinstance(a, (int, float)) and isinstance(b, (int, float))]
    if not xs:
        return None
    d = [b - a for a, b in xs]
    md, sd = statistics.mean(d), (statistics.stdev(d) if len(d) > 1 else 0.0)
    out = {"label": label, "n": len(d), "mean_a": round(statistics.mean(x[0] for x in xs), 3),
           "mean_b": round(statistics.mean(x[1] for x in xs), 3),
           "mean_diff": round(md, 3), "sd": round(sd, 3),
           "frac_b_lower": round(sum(1 for v in d if v < 0) / len(d), 3)}
    try:
        from scipy import stats
        t, p = stats.ttest_rel([x[0] for x in xs], [x[1] for x in xs])
        w = stats.wilcoxon([x[0] for x in xs], [x[1] for x in xs]) if len(d) > 5 else None
        out.update({"t": round(float(t), 3), "p_ttest": float(f"{p:.3e}"),
                    "p_wilcoxon": float(f"{w.pvalue:.3e}") if w is not None else None})
    except Exception:
        se = sd / (len(d) ** 0.5) if sd else 0.0
        out["t"] = round(md / se, 3) if se else None
    rnd = random.Random(7)
    bs = sorted(statistics.mean([d[rnd.randrange(len(d))] for _ in d]) for _ in range(2000))
    out["mean_diff_ci95"] = [round(bs[50], 3), round(bs[1949], 3)]
    print(f"[neutral] {label}: n={out['n']} mean {out['mean_a']} -> {out['mean_b']} "
          f"(diff {out['mean_diff']}, 95% CI {out['mean_diff_ci95']}, "
          f"p={out.get('p_ttest')})", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--records", default=RECORDS)
    ap.add_argument("--gates", default=GATES)
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()

    recs = [json.loads(l) for l in open(a.records, encoding="utf-8") if l.strip()]
    orig = {}
    for l in open(a.gates, encoding="utf-8"):
        if l.strip():
            g = json.loads(l)
            sc = g.get("scores") or {}
            if isinstance(sc, str):
                sc = json.loads(sc.replace("'", '"'))
            orig[str(g["QuestionId"])] = sc
    print(f"[neutral] {len(recs)} records, model={MODEL}", flush=True)

    client = OpenAI(api_key=load_key(), base_url=BASE_URL)
    jobs = [(i, r) for i, r in enumerate(recs)]

    def work(job):
        i, r = job
        s, p, reason = score_once(client, neutral_user(r))
        return {"QuestionId": str(r["QuestionId"]), "score": s, "pass": p, "reason": reason}

    rows = []
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        for k, out in enumerate(ex.map(work, jobs), 1):
            rows.append(out)
            if k % 50 == 0:
                print(f"[neutral] {k}/{len(jobs)}", flush=True)

    with open(a.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    merged = []
    for r in rows:
        q = r["QuestionId"]
        o = orig.get(q, {})
        merged.append({"QuestionId": q, "s1_single": o.get("s1_single"),
                       "s2_reports": o.get("s2_reports"),
                       "s2_neutral": r["score"], "pass_neutral": r["pass"]})

    rep = {"model": MODEL, "n": len(rows),
           "n_scored": sum(1 for r in rows if isinstance(r["score"], (int, float))),
           "formats": {}}
    for key, lab in (("s2_reports", "original raw-JSON notes"),
                     ("s2_neutral", "neutral natural-language notes")):
        passrate = None
        if key == "s2_neutral":
            passrate = round(sum(1 for r in rows if r["pass"]) / max(1, len(rows)), 3)
        rep["formats"][key] = {"label": lab, "mean": round(statistics.mean(
            [r[key] for r in merged if isinstance(r[key], (int, float))]), 3),
            "pass_rate": passrate}
    # 核心对照：中性格式下的 C2 是否仍然被压低
    rep["pair_neutral_vs_single"] = paired(merged, "s1_single", "s2_neutral",
                                           "C2 neutral vs C1")
    rep["pair_raw_vs_single"] = paired(merged, "s1_single", "s2_reports", "C2 raw vs C1")
    rep["pair_neutral_vs_raw"] = paired(merged, "s2_reports", "s2_neutral",
                                        "raw -> neutral (format artifact)")
    with open(REPORT, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=1, ensure_ascii=False)
    print(f"[neutral] -> {a.out}\n[neutral] -> {REPORT}", flush=True)


if __name__ == "__main__":
    main()
