import json

with open(r"d:\SO\stackoverflow_agree_disagree_2years\scripts\high_conf_wrong_cases.jsonl", encoding="utf-8") as f:
    cases = [json.loads(l) for l in f]

tea = {}
with open(r"d:\SO\stackoverflow_agree_disagree_2years\scripts\teacher_val_trajectories.jsonl", encoding="utf-8") as f:
    for line in f:
        t = json.loads(line)
        tea[t["QuestionId"]] = t

for c in cases:
    qid = c["QuestionId"]
    t = tea.get(qid)
    print()
    print("#" * 75)
    print(f"Q{qid} | gold={c['gold']} stu={c['student_top1']} vote={c['vote_top1']} margin={c['margin']} scores={c['vote_scores']}")
    print(f"Title: {c['title'][:75]}")

    a4 = c.get("student_a4", {})
    print("\n[Student A4]")
    for x in a4.get("ranking", []):
        print(f"  {x['candidate']} p={x['p_best']}: {x.get('reason','')}")

    if not t:
        print("[Teacher: not in val traj]")
        continue
    traj = t.get("trajectory", {})
    prof = traj.get("profile", {})
    exams = traj.get("examinations", {})
    crits = traj.get("critiques", {})
    trank = traj.get("ranking", [])

    if prof:
        print(f"\n[Teacher A1] intent={prof.get('intent_type')} xy={prof.get('xy_problem_suspected')}")
        print(f"  success: {str(prof.get('success_criteria',''))[:85]}")

    if exams:
        print("\n[Teacher A2]")
        for letter, e in exams.items():
            if isinstance(e, dict):
                print(f"  {letter}: {e.get('code_verifiable')} issues={e.get('issues',[])} vc={e.get('version_consistency','')}")
            else:
                print(f"  {letter}: {str(e)[:120]}")

    if crits:
        print("\n[Teacher A3]")
        for letter, cr in crits.items():
            sc = cr.get("scores", {})
            tc = str(cr.get("top_concern", ""))[:65]
            print(f"  {letter}: {sc} concern={tc}")

    if trank:
        print("\n[Teacher A4]")
        for x in trank:
            print(f"  {x['candidate']} p={x.get('p_best')}: {str(x.get('reason',''))[:65]}")
