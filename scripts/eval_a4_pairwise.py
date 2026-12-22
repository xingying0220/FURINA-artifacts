#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""口径对照实验：C1 学生稿 vs gold 采纳答案 的成对盲评（Lei2025 式相对比较口径）
- 纯 API（DeepSeek-Flash），不占 GPU
- 每题两个方向（A=student/B=gold 与互换）去位置偏差：
  两方向都判 student -> student_win；都判 gold -> gold_win；不一致 -> tie
- 用途：演示"同一批数据、换个评审口径结论反转"——绝对分口径 gold 6.83 > student 5.47，
  相对比较口径下 student 预计能赢下可观比例（LLM judge 偏好结构完整的长答案），
  以此回应 Lei2025 的"生成优于人类"结论并定位其口径局限。
"""
import json, statistics, time
from concurrent.futures import ThreadPoolExecutor

from eval_a5_gate import load_key, extract_json
from openai import OpenAI

RECORDS = "/root/autodl-tmp/a4gen/records.jsonl"
OUT = "/root/autodl-tmp/a4gen/pairwise.jsonl"

PAIR_SYSTEM = (
    "You are comparing two answers (A and B) to the same question. Rule ONLY on the "
    "materials provided; do not use outside knowledge to judge correctness. Consider: "
    "which answer better solves the question — correctness, completeness, actionability, "
    "clarity. Return exactly one compact JSON object, no fences, no extra text. "
    'Schema: {"better": "A"|"B"|"tie", "reason": "<=15 words"}'
)


def trunc(s, n):
    return s if len(s) <= n else s[:n] + f"\n...[truncated, {len(s)-n} more chars]"


def pair_user(title, body, ans_a, ans_b):
    return (f"Question title: {title}\nQuestion body:\n{trunc(body, 1500)}\n\n"
            f"Answer A:\n{trunc(ans_a, 3000)}\n\n"
            f"Answer B:\n{trunc(ans_b, 3000)}")


def ask(client, user, tries=5):
    delay = 2.0
    last = None
    for _ in range(tries):
        try:
            r = client.chat.completions.create(
                model="deepseek-flash",
                messages=[{"role": "system", "content": PAIR_SYSTEM},
                          {"role": "user", "content": user}],
                temperature=0, max_tokens=512,
                extra_body={"thinking": {"type": "disabled"}})
            raw = r.choices[0].message.content
            data = extract_json(raw)
            if data is not None and data.get("better") in ("A", "B", "tie"):
                return str(data["better"]), str(data.get("reason", ""))[:120]
            last = "unparseable: " + raw[:160]
        except Exception as e:
            last = repr(e)
        time.sleep(delay)
        delay = min(delay * 2, 30)
    print(f"[pair] FAIL after retries: {last}", flush=True)
    return None, last


def main():
    recs = [json.loads(l) for l in open(RECORDS, encoding="utf-8") if l.strip()]
    print(f"[pair] {len(recs)} records", flush=True)
    client = OpenAI(api_key=load_key(), base_url="https://api.deepseek.com",
                    timeout=180, max_retries=0)

    jobs2 = []
    for i, r in enumerate(recs):
        jobs2.append((i, 0, pair_user(r["title"], r["body"], r["draft"], r["target"])))
        jobs2.append((i, 1, pair_user(r["title"], r["body"], r["target"], r["draft"])))
    grid = [[None, None] for _ in recs]
    reasons = [["", ""] for _ in recs]

    def work2(j):
        i, d, u = j
        b, why = ask(client, u)
        return i, d, b, why

    with ThreadPoolExecutor(max_workers=8) as ex:
        done = 0
        for i, d, b, why in ex.map(work2, jobs2):
            grid[i][d] = b
            reasons[i][d] = why
            done += 1
            if done % 40 == 0:
                print(f"[pair] {done}/{len(jobs2)}", flush=True)

    with open(OUT, "w", encoding="utf-8") as f:
        for r, g, w in zip(recs, grid, reasons):
            f.write(json.dumps({
                "QuestionId": r["QuestionId"],
                "dir1": g[0], "dir2": g[1],          # dir1: A=student; dir2: A=gold
                "reasons": w,
            }, ensure_ascii=False) + "\n")

    sw = gw = tie = bad = 0
    for g in grid:
        d1, d2 = g
        if d1 is None or d2 is None:
            bad += 1
            continue
        s1 = (d1 == "A")            # dir1 里 student 在 A 位
        s2 = (d2 == "B")            # dir2 里 student 在 B 位
        if s1 and s2:
            sw += 1
        elif (not s1) and (not s2):
            gw += 1
        else:
            tie += 1
    n = sw + gw + tie
    print("\n=== pairwise C1 student vs gold (Lei2025-style relative judge) ===",
          flush=True)
    print(f"valid={n} bad={bad}  student_win={sw} ({sw/max(n,1):.3f})  "
          f"gold_win={gw} ({gw/max(n,1):.3f})  inconsistent(tie)={tie} ({tie/max(n,1):.3f})",
          flush=True)
    try:
        from scipy.stats import binomtest
        p = binomtest(min(sw, gw), sw + gw, 0.5).pvalue
        print(f"sign_p(student vs gold wins)={p:.4f}", flush=True)
    except Exception:
        pass
    print("NOTE: absolute-scale gate says gold 6.83 > student 5.47; relative pairwise "
          "may flip for a subset -> protocol determines conclusion.", flush=True)
    print("PAIR_OK", flush=True)


if __name__ == "__main__":
    main()
