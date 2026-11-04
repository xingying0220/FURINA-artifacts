import json
with open(r"d:\SO\stackoverflow_agree_disagree_2years\scripts\high_conf_wrong_cases.jsonl", encoding="utf-8") as f:
    cases = [json.loads(l) for l in f]

for c in cases:
    print()
    print("#" * 80)
    print(f"Q{c['QuestionId']} | gold={c['gold']} stu={c['student_top1']} vote={c['vote_top1']} margin={c['margin']} scores={c['vote_scores']}")
    print(f"Title: {c['title'][:80]}")
    print(f"Tags: {c['tags'][:60]}")

    # 学生 A4
    a4 = c.get("student_a4", {})
    print("\n[Student A4]")
    for x in a4.get("ranking", []):
        print(f"  {x['candidate']} p={x['p_best']}: {x.get('reason','')}")

    # 教师轨迹
    tt = c.get("teacher_trajectory", {})
    prof = tt.get("profile", {})
    exams = tt.get("examinations", {})
    crits = tt.get("critiques", {})
    trank = tt.get("ranking", [])

    if prof:
        print(f"\n[Teacher A1] intent={prof.get('intent_type')} xy={prof.get('xy_problem_suspected')}")
        print(f"  success: {str(prof.get('success_criteria',''))[:90]}")

    if exams:
        print("\n[Teacher A2]")
        for letter, e in exams.items():
            cv = e.get("code_verifiable")
            issues = e.get("issues", [])
            print(f"  {letter}: {cv}  issues={issues}")

    if crits:
        print("\n[Teacher A3]")
        for letter, cr in crits.items():
            sc = cr.get("scores", {})
            tc = str(cr.get("top_concern", ""))[:70]
            print(f"  {letter}: scores={sc}  top_concern={tc}")

    if trank:
        print("\n[Teacher A4]")
        for x in trank:
            print(f"  {x['candidate']} p={x.get('p_best')}: {str(x.get('reason',''))[:70]}")
