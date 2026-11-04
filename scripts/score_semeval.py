#!/usr/bin/env python
"""Score zero-shot SemEval-2017 Task 3 Subtask A runs (top-1 selection only).

我们只输出一个字母，所以可比指标是 Acc@1（首选是否为 Good），对应官方
results 表里的 Acc 列，以及 IR baseline 的 ACC@01。同时报告：
  - random_pick：每题按 Good 占比的期望命中率（随机选一条的期望 Acc）
  - order_first：官方 IR baseline（按线程原顺序取第一条）的 Acc@1
  - map_at_1：只检索一条时的 AP（命中记 1/R_q），仅作次要参考
"""
import argparse
import json
import statistics


def load_jsonl(p):
    out = []
    with open(p, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--key", required=True)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    key = {r["QuestionId"]: r for r in load_jsonl(args.key)}
    res = {r["QuestionId"]: r for r in load_jsonl(args.results)}

    hit, n, miss, map1 = 0, 0, 0, 0.0
    scorable_hit, scorable_n = 0, 0
    rand_exp, order_hit = 0.0, 0
    bad_pick = 0

    for qid, k in key.items():
        r = res.get(qid)
        if r is None:
            miss += 1
            continue
        good = set(k["gold_good"])
        labels = k["labels"]
        n_lab = len(labels)
        rand_exp += len(good) / n_lab

        pred = r.get("student_top_letter")
        n += 1
        if "/" in str(pred):
            pred = str(pred).split("/")[0]
        if pred in good:
            hit += 1
            map1 += 1.0 / len(good) if good else 0.0
        if labels.get(pred) == "Bad":
            bad_pick += 1
        if good:
            scorable_n += 1
            if pred in good:
                scorable_hit += 1
        # 官方 IR baseline：按线程原顺序取第一条（letter A）
        if labels.get("A") in good or "A" in good:
            order_hit += 1

    total = len(key)
    acc = hit / n if n else 0.0
    scorable_acc = scorable_hit / scorable_n if scorable_n else 0.0
    rep = {
        "dataset": "SemEval-2017 Task 3 Subtask A (English, Qatar Living)",
        "n_threads": total,
        "n_scored": n,
        "n_missing": miss,
        "n_scorable_with_good": scorable_n,
        "acc_at_1": round(acc, 4),
        "acc_at_1_scorable": round(scorable_acc, 4),
        "random_expected_acc": round(rand_exp / total, 4),
        "order_first_acc": round(order_hit / total, 4),
        "map_at_1": round(map1 / n, 4),
        "predicted_bad_rate": round(bad_pick / n, 4),
        "ceiling_acc": round(scorable_n / total, 4),
    }
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(rep, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
