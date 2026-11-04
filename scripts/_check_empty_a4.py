import json
with open(r"d:\SO\stackoverflow_agree_disagree_2years\scripts\high_conf_wrong_cases.jsonl", encoding="utf-8") as f:
    cases = [json.loads(l) for l in f]
for c in cases:
    if str(c["QuestionId"]) in ("79016406", "79700910"):
        print(f"\n=== Q{c['QuestionId']} student_a4 raw ===")
        print(json.dumps(c.get("student_a4", {}), ensure_ascii=False, indent=2)[:1500])
