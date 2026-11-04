import json
with open(r"d:\SO\stackoverflow_agree_disagree_2years\scripts\high_conf_wrong_cases.jsonl", encoding="utf-8") as f:
    cases = [json.loads(l) for l in f]
for c in cases:
    if str(c["QuestionId"]) == "79883672":
        print("=" * 80)
        print(f"Q{c['QuestionId']} | gold={c['gold']} stu={c['student_top1']} vote={c['vote_top1']} margin={c['margin']} scores={c['vote_scores']}")
        print(f"Title: {c['title']}")
        print(f"Tags: {c['tags']}")
        print("\n=== QUESTION BODY ===")
        print(c["question_body"])
        for letter, info in c["candidates"].items():
            print(f"\n=== CANDIDATE {letter} (score={info['score']}) ===")
            print(info["body"])
        break
