import json
with open(r"d:\SO\stackoverflow_agree_disagree_2years\scripts\high_conf_wrong_cases.jsonl", encoding="utf-8") as f:
    cases = [json.loads(l) for l in f]
print(f"cases: {len(cases)}")
for c in cases:
    print()
    print("=" * 70)
    print(f"Q{c['QuestionId']} | gold={c['gold']} stu={c['student_top1']} vote={c['vote_top1']} margin={c['margin']} scores={c['vote_scores']}")
    print(f"Title: {c['title'][:90]}")
    print(f"Tags: {c['tags'][:70]}")
    a4 = c.get("student_a4", {})
    rk = a4.get("ranking", [])
    for x in rk:
        reason = str(x.get("reason", ""))[:90]
        print(f"  A4 -> {x.get('candidate')} p={x.get('p_best')} : {reason}")
    tt = c.get("teacher_trajectory", {})
    a1 = tt.get("a1") or tt.get("profile") or {}
    if a1:
        sc = str(a1.get("success_criteria", ""))[:80]
        print(f"  T-A1 intent={a1.get('intent_type')} xy={a1.get('xy_problem_suspected')} success={sc}")
