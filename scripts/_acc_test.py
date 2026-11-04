import json

p = "/root/autodl-tmp/student_combo_test_results.jsonl"
rows = [json.loads(l) for l in open(p)]
ok = [r for r in rows if r.get("status", "ok") == "ok"]
acc = sum(1 for r in ok if r.get("student_top_letter") == r.get("gold_letter")) / len(ok)
routed = sum(1 for r in ok if r.get("routed"))
print(f"test combo: n={len(ok)}/{len(rows)} acc={acc:.4f} routed={routed} ({routed/len(ok)*100:.1f}%)")
