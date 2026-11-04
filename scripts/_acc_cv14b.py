import json

for tag in ["full", "woA2_a3route", "woA2", "woA4"]:
    p = f"/root/autodl-tmp/ablation/student_cv14b_{tag}.jsonl"
    rows = [json.loads(l) for l in open(p)]
    ok = [r for r in rows if r.get("status", "ok") == "ok"]
    pick = [r.get("student_top_letter") for r in ok]
    gold = [r.get("gold_letter") for r in ok]
    acc = sum(1 for a, b in zip(pick, gold) if a == b) / len(ok)
    print(f"cv14b_{tag}: n={len(ok)} acc={acc:.4f}")
