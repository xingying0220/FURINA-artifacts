#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""A5 生成分支：教师 DeepSeek-Flash 质量闸门打分（1-10 绝对分，<6 拦截）。

读 eval_a4_generation.py 的 records.jsonl，同题 5 次打分（temperature=0）:
  S1 blind(draft)        C1 单次草稿盲评（主基线）
  S2 report(draft+A2/A3) C2 文本串联：闸门看到学生审查报告（草稿不变）
  S3 blind(revised)      C3 工具门控修订稿盲评
  S4 blind(draft_noret)  C4 推理期去检索草稿盲评
  S5 blind(draft_hyde)   C5 HyDE 重检索草稿盲评（盲评模板同构，闸门不知配置身份）
  S0 blind(gold target)  采纳答案锚点，校准绝对分尺度
盲评模板 S1/S3/S4/S0 逐字同构，闸门不知道配置身份。

输出 gates.jsonl + 汇总（均分/放行率/配对 Δ/符号检验/代码题分段/改好改坏）。
"""
import argparse
import json
import os
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from openai import OpenAI

BASE = "/root/autodl-tmp"
RECORDS = f"{BASE}/a4gen/records.jsonl"
OUT = f"{BASE}/a4gen/gates.jsonl"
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

# 三维口径（§1.5 第4条，仅扩样新数据；借鉴 Lei2025 helpfulness/correctness/detail 分解）
D3_SYSTEM = (
    "You are the single-round quality gate for a generated answer to a zero-answer question. "
    "Rule ONLY on the materials provided. Be terse; this is machine-reading data. "
    "Return exactly one compact JSON object, no fences, no extra text. Schema:\n"
    '{"helpfulness": 7, "correctness": 7, "detail": 7, "reason": "<=20 words"}\n'
    "All three are 1-10 integers. helpfulness = does it remove the asker's blocker; "
    "correctness = technical accuracy of every claim, API and parameter; "
    "detail = completeness and reproducibility for a reader with only this answer."
)


def load_key():
    for line in open(f"{BASE}/.env"):
        if line.startswith("DEEPSEEK_API_KEY="):
            return line.strip().split("=", 1)[1]
    raise SystemExit("DEEPSEEK_API_KEY missing")


def extract_json(text):
    s = text.find("{")
    if s < 0:
        return None
    depth, in_str, esc = 0, False, False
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


def trunc(s, n):
    return s if len(s) <= n else s[:n] + f"\n...[truncated, {len(s)-n} more chars]"


def blind_user(title, body, answer):
    # S1/S3/S0 逐字同构：仅答案内容不同
    return (f"Question title: {title}\nQuestion body:\n{trunc(body, 1500)}\n\n"
            f"Candidate answer:\n{trunc(answer, 3000)}")


def report_user(rec):
    # C2：闸门看到 A2/A3 文本审查报告（与生成分支原设计一致）
    parts = [f"Candidate answer:\n{trunc(rec['draft'], 3000)}",
             f"A2 verification of the candidate: {json.dumps(rec.get('a2'), ensure_ascii=False)}",
             f"A3 critique of the candidate: {json.dumps(rec.get('a3'), ensure_ascii=False)}"]
    return "\n\n".join(parts)


def score_once(client, system, user, tries=5):
    delay = 2.0
    last = None
    for i in range(tries):
        try:
            r = client.chat.completions.create(
                model=MODEL,
                messages=[{"role": "system", "content": system},
                          {"role": "user", "content": user}],
                temperature=0, max_tokens=512, extra_body=NO_THINK)
            raw = r.choices[0].message.content
            data = extract_json(raw)
            if data is not None and isinstance(data.get("score"), (int, float)):
                return float(data["score"]), bool(data.get("pass", False)), \
                       data.get("reason", "")
            last = "unparseable: " + raw[:200]
        except Exception as e:
            last = repr(e)
        time.sleep(delay)
        delay = min(delay * 2, 30)
    print(f"[gate] FAIL after retries: {last}", flush=True)
    return None, None, last


def score_d3_once(client, system, user, tries=5):
    delay = 2.0
    last = None
    for i in range(tries):
        try:
            r = client.chat.completions.create(
                model=MODEL,
                messages=[{"role": "system", "content": system},
                          {"role": "user", "content": user}],
                temperature=0, max_tokens=512, extra_body=NO_THINK)
            raw = r.choices[0].message.content
            data = extract_json(raw)
            if data is not None and all(
                    isinstance(data.get(k), (int, float))
                    for k in ("helpfulness", "correctness", "detail")):
                return (float(data["helpfulness"]), float(data["correctness"]),
                        float(data["detail"]), data.get("reason", ""))
            last = "unparseable: " + raw[:200]
        except Exception as e:
            last = repr(e)
        time.sleep(delay)
        delay = min(delay * 2, 30)
    print(f"[gate] D3 FAIL after retries: {last}", flush=True)
    return None, None, None, last


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", default=RECORDS)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--dims3_out", default=None,
                    help="三维口径(h/c/d)第二遍输出路径；给出则运行双口径")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    recs = [json.loads(l) for l in open(args.records, encoding="utf-8")]
    print(f"[gate] {len(recs)} records, model={MODEL}", flush=True)
    client = OpenAI(api_key=load_key(), base_url=BASE_URL, timeout=180, max_retries=0)

    jobs = []  # (row_idx, key, system, user)
    for i, r in enumerate(recs):
        jobs += [
            (i, "s1_single",  GATE_SYSTEM, blind_user(r["title"], r["body"], r["draft"])),
            (i, "s2_reports", GATE_SYSTEM, report_user(r)),
            (i, "s3_tooloop", GATE_SYSTEM, blind_user(r["title"], r["body"], r["revised"])),
            (i, "s4_noret",   GATE_SYSTEM, blind_user(r["title"], r["body"], r["draft_noret"])),
            (i, "s5_hyde",    GATE_SYSTEM, blind_user(r["title"], r["body"],
                                                      r.get("draft_hyde") or r["draft"])),
            (i, "s0_gold",    GATE_SYSTEM, blind_user(r["title"], r["body"], r["target"])),
        ]
    grid = [[None] * 6 for _ in recs]
    reasons = [[""] * 6 for _ in recs]
    keys = ["s1_single", "s2_reports", "s3_tooloop", "s4_noret", "s5_hyde", "s0_gold"]
    done = [0]

    def work(job):
        i, key, sy, ut = job
        sc, ps, rs = score_once(client, sy, ut)
        done[0] += 1
        if done[0] % 20 == 0:
            print(f"[gate] {done[0]}/{len(jobs)}", flush=True)
        return i, keys.index(key), sc, ps, rs

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for i, j, sc, ps, rs in ex.map(work, jobs):
            grid[i][j] = sc
            reasons[i][j] = rs

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for r, row, why in zip(recs, grid, reasons):
            f.write(json.dumps({
                "QuestionId": r["QuestionId"],
                "tool_verdict": r["tool_verdict"],
                "revised_triggered": r["revised_triggered"],
                "noret_applicable": r.get("noret_applicable", False),
                "has_code": "```" in r["draft"],
                "scores": dict(zip(keys, row)),
                "reasons": dict(zip(keys, why)),
            }, ensure_ascii=False) + "\n")

    # ---- 汇总 ----
    def col(k):
        j = keys.index(k)
        return [row[j] for row in grid if row[j] is not None]

    def stat(k):
        v = col(k)
        return (f"{k}: n={len(v)} mean={statistics.mean(v):.3f} "
                f"median={statistics.median(v):.1f} "
                f"pass>=6={sum(1 for x in v if x >= 6)/len(v):.3f}")

    print("\n=== gate scores ===")
    for k in keys:
        print(stat(k))

    def paired(ka, kb, label, subset=None):
        ja, jb = keys.index(ka), keys.index(kb)
        ds, pos, neg = [], 0, 0
        for i, row in enumerate(grid):
            if subset is not None and not subset(recs[i]):
                continue
            if row[ja] is None or row[jb] is None:
                continue
            d = row[jb] - row[ja]
            ds.append(d)
            pos += d > 0
            neg += d < 0
        if not ds:
            print(f"{label}: no pairs")
            return
        p = None
        try:
            from scipy.stats import binomtest
            p = binomtest(min(pos, neg), pos + neg, 0.5).pvalue
        except Exception:
            pass
        print(f"{label}: meanΔ={statistics.mean(ds):+.3f} "
              f"better={pos} worse={neg} tie={len(ds)-pos-neg}"
              f"{'' if p is None else f' sign_p={p:.4f}'}")

    print("\n=== paired deltas ===")
    paired("s1_single", "s2_reports", "C2 text-pipeline vs C1 (all)")
    paired("s1_single", "s3_tooloop", "C3 tool-loop     vs C1 (all)")
    paired("s1_single", "s4_noret",   "C4 no-retrieval  vs C1 (all)")
    paired("s1_single", "s4_noret",
           "C4 vs C1 [cases-removed subset]",
           subset=lambda r: r.get("noret_applicable", False))
    paired("s1_single", "s4_noret",
           "C4 vs C1 [draft actually changed]",
           subset=lambda r: r.get("noret_applicable", False)
                            and r.get("draft_noret") != r.get("draft"))
    paired("s1_single", "s5_hyde",    "C5 hyde-retrieval vs C1 (all)")
    paired("s4_noret",  "s5_hyde",    "C5 hyde-retrieval vs C4 (retrieval-quality axis)")
    paired("s1_single", "s5_hyde",
           "C5 vs C1 [hyde cases found]",
           subset=lambda r: r.get("hyde_case_n", 0) > 0)
    paired("s0_gold", "s1_single", "student draft   vs gold anchor")
    paired("s1_single", "s2_reports", "C2 vs C1 [code questions]",
           subset=lambda r: "```" in r["draft"])
    paired("s1_single", "s3_tooloop", "C3 vs C1 [code questions]",
           subset=lambda r: "```" in r["draft"])
    paired("s1_single", "s2_reports", "C2 vs C1 [non-code]",
           subset=lambda r: "```" not in r["draft"])
    paired("s1_single", "s3_tooloop", "C3 vs C1 [non-code]",
           subset=lambda r: "```" not in r["draft"])

    print("\n=== C3 tool-loop revision cases only ===")
    trig = [i for i, r in enumerate(recs) if r["revised_triggered"]]
    print(f"triggered: {len(trig)}/{len(recs)}")
    if trig:
        better = worse = tie = 0
        for i in trig:
            s1, s3 = grid[i][0], grid[i][2]
            if s1 is None or s3 is None:
                continue
            better += s3 > s1
            worse += s3 < s1
            tie += s3 == s1
            print(f"  Q{recs[i]['QuestionId']} {s1:g} -> {s3:g} "
                  f"({'better' if s3 > s1 else 'worse' if s3 < s1 else 'tie'})")
        print(f"revision outcome: better={better} worse={worse} tie={tie}")

    # ---- 三维口径第二遍（仅当 --dims3_out 给出；扩样新数据专用，双口径并报） ----
    if args.dims3_out:
        print("\n=== D3 pass (helpfulness/correctness/detail) ===", flush=True)
        D3DIMS = ["helpfulness", "correctness", "detail"]
        d3 = [[None] * 6 for _ in recs]      # d3[i][j] = (h, c, d)，j 与 keys 对齐
        d3_done = [0]

        def work_d3(job):
            i, key, sy, ut = job
            out = score_d3_once(client, D3_SYSTEM, ut)
            d3_done[0] += 1
            if d3_done[0] % 20 == 0:
                print(f"[gate] D3 {d3_done[0]}/{len(jobs)}", flush=True)
            return i, keys.index(key), out

        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            for i, j, (h, c, d, why) in ex.map(work_d3, jobs):
                d3[i][j] = (h, c, d)

        with open(args.dims3_out, "w", encoding="utf-8") as f:
            for r, row in zip(recs, d3):
                f.write(json.dumps({
                    "QuestionId": r["QuestionId"],
                    "d3": {k: (list(v) if v else None) for k, v in zip(keys, row)},
                }, ensure_ascii=False) + "\n")
        print(f"[gate] D3 written -> {args.dims3_out}")

        # 逐 key 逐维均分
        for j, k in enumerate(keys):
            vals = [row[j] for row in d3 if row[j] is not None]
            if vals:
                ms = [statistics.mean([v[dj] for v in vals]) for dj in range(3)]
                print(f"{k}: " + "  ".join(f"{d}={m:.3f}" for d, m in zip(D3DIMS, ms)))

        # 逐维核心配对差
        def d3_paired(ka, kb, label):
            ja, jb = keys.index(ka), keys.index(kb)
            for dj, dim in enumerate(D3DIMS):
                ds, pos, neg = [], 0, 0
                for i in range(len(recs)):
                    a, b = d3[i][ja], d3[i][jb]
                    if a is None or b is None:
                        continue
                    diff = b[dj] - a[dj]
                    ds.append(diff)
                    pos += diff > 0
                    neg += diff < 0
                if not ds:
                    print(f"{label} [{dim}]: no pairs")
                    continue
                p = None
                try:
                    from scipy.stats import binomtest
                    p = binomtest(min(pos, neg), pos + neg, 0.5).pvalue
                except Exception:
                    pass
                print(f"{label} [{dim}]: meanD={statistics.mean(ds):+.3f} "
                      f"better={pos} worse={neg}{'' if p is None else f' sign_p={p:.4f}'}")

        d3_paired("s1_single", "s2_reports", "C2 vs C1")
        d3_paired("s1_single", "s4_noret", "C4 vs C1")
        d3_paired("s1_single", "s5_hyde", "C5 vs C1")
        d3_paired("s0_gold", "s1_single", "student vs gold")
    print("\nDONE")


if __name__ == "__main__":
    main()
