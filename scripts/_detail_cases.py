import json
with open(r"d:\SO\stackoverflow_agree_disagree_2years\scripts\high_conf_wrong_cases.jsonl", encoding="utf-8") as f:
    cases = [json.loads(l) for l in f]

# 详细看 3 个案例: Q79883672 (C# EF), Q79559857 (R gt), Q79794791 (C++ atomic)
targets = ["79883672", "79559857", "79794791"]
for c in cases:
    if str(c["QuestionId"]) not in targets:
        continue
    print()
    print("#" * 80)
    print(f"Q{c['QuestionId']} | gold={c['gold']} stu={c['student_top1']} vote={c['vote_top1']} margin={c['margin']}")
    print(f"Title: {c['title']}")
    print(f"Tags: {c['tags']}")
    print(f"\n--- Question ---")
    print(c["question_body"][:1200])
    print(f"\n--- Candidates ---")
    for letter, info in c["candidates"].items():
        print(f"\n[{letter}] (score={info['score']})")
        print(info["body"][:1000])
    print(f"\n--- Student A4 ---")
    a4 = c.get("student_a4", {})
    for x in a4.get("ranking", []):
        print(f"  {x['candidate']} p={x['p_best']}: {x.get('reason','')}")
    print(f"  disputed={a4.get('disputed')}")
    tt = c.get("teacher_trajectory", {})
    print(f"\n--- Teacher A1 ---")
    print(json.dumps(tt.get("a1") or tt.get("profile") or {}, ensure_ascii=False, indent=2)[:800])
    print(f"\n--- Teacher A2 ---")
    print(json.dumps(tt.get("a2") or tt.get("verification") or {}, ensure_ascii=False, indent=2)[:1200])
    print(f"\n--- Teacher A3 ---")
    print(json.dumps(tt.get("a3") or tt.get("critique") or {}, ensure_ascii=False, indent=2)[:1200])
