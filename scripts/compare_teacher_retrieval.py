#!/usr/bin/env python
import json

def teacher_acc(path):
    ok = 0; correct = 0; total = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except Exception:
                continue
            if r.get("status") != "ok":
                continue
            ok += 1
            t = r.get("trajectory", {})
            ranking = t.get("ranking", [])
            gold = r.get("gold_letter")
            if not ranking or not gold:
                continue
            top1 = ranking[0].get("candidate", "") if isinstance(ranking[0], dict) else ranking[0]
            total += 1
            if top1 == gold:
                correct += 1
    return ok, total, correct / total if total else 0

# 无检索
ok, t, acc = teacher_acc("/root/autodl-tmp/teacher_trajectories_t3.jsonl")
print(f"No retrieval:   ok={ok} evaluated={t} acc={acc:.4f}")

# 有检索
ok2, t2, acc2 = teacher_acc("/root/autodl-tmp/teacher_trajectories_t3_retrieval.jsonl")
print(f"With retrieval: ok={ok2} evaluated={t2} acc={acc2:.4f}")

print(f"Delta: {(acc2 - acc) * 100:+.2f}pp")
