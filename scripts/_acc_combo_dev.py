import json
rows = [json.loads(l) for l in open("/root/autodl-tmp/student_combo_dev_results.jsonl")]
ok = [r for r in rows if r.get("status") == "ok"]
print("n_rows", len(rows), "n_ok", len(ok))
print("acc", sum(1 for r in ok if r.get("student_top_letter") == r.get("gold_letter")) / max(len(ok), 1))
print("keys", list(rows[0].keys()) if rows else None)
