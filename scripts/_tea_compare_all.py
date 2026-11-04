import json
from collections import Counter

with open(r"d:\SO\stackoverflow_agree_disagree_2years\scripts\all_wrong_cases_v2.json", encoding="utf-8") as f:
    cases = json.load(f)

# 加载教师val轨迹
tea = {}
with open(r"d:\SO\stackoverflow_agree_disagree_2years\scripts\teacher_val_trajectories.jsonl", encoding="utf-8") as f:
    for line in f:
        t = json.loads(line)
        tea[t["QuestionId"]] = t

# 1. 声称金标答案有缺陷的案例 + 教师对照
claim_cases = []
for c in cases:
    if c["stu_p"] < 0.6: continue
    gr = c["gold_reason"].lower()
    if any(k in gr for k in ["non-existent", "invent", "nonexistent", "does not exist", "not exist",
                              "invalid", "unsupported", "syntax error", "compile", "non-executable",
                              "fail", "wrong", "incorrect", "broken", "flawed", "deprecated", "outdated"]):
        claim_cases.append(c)

print(f"声称金标有缺陷的案例: {len(claim_cases)}")

# 教师对照：教师是否也选了和学生一样的答案
tea_agree = 0
tea_disagree = 0
tea_missing = 0
tea_wrong_too = 0  # 教师也选错
tea_correct = 0    # 教师选对（金标）
for c in claim_cases:
    t = tea.get(c["qid"])
    if not t:
        tea_missing += 1
        continue
    traj = t.get("trajectory", {})
    trank = traj.get("ranking", [])
    if not trank:
        tea_missing += 1
        continue
    tea_top = trank[0].get("candidate") or trank[0].get("answer_id")
    if tea_top == c["stu"]:
        tea_agree += 1
        tea_wrong_too += 1
    elif tea_top == c["gold"]:
        tea_disagree += 1
        tea_correct += 1
    else:
        tea_disagree += 1

print(f"  教师也选学生答案(都错): {tea_agree}")
print(f"  教师选金标(教师对): {tea_correct}")
print(f"  教师选其他: {tea_disagree - tea_correct}")
print(f"  教师轨迹缺失: {tea_missing}")

# 2. 详细看教师选对但学生选错的案例（真正的学生幻觉）
print(f"\n=== 教师选对但学生选错（可能是学生/检索问题）===")
stu_halluc = []
for c in claim_cases:
    t = tea.get(c["qid"])
    if not t: continue
    traj = t.get("trajectory", {})
    trank = traj.get("ranking", [])
    if not trank: continue
    tea_top = trank[0].get("candidate") or trank[0].get("answer_id")
    if tea_top == c["gold"]:
        stu_halluc.append(c)
        print(f"\n  Q{c['qid']} gold={c['gold']} stu={c['stu']} sp={c['stu_p']} | {c['title'][:45]}")
        print(f"    学生对金标的断言: {c['gold_reason'][:100]}")
        # 教师A2对金标的验证
        exams = traj.get("examinations", {})
        gold_exam = exams.get(c["gold"], {})
        if isinstance(gold_exam, dict):
            print(f"    教师A2金标验证: {gold_exam.get('code_verifiable')} issues={gold_exam.get('issues',[])}")

print(f"\n教师选对学生选错的案例数: {len(stu_halluc)}")

# 3. 教师也选错的案例（base模型系统性问题）
print(f"\n=== 教师也选错（base模型与社区分歧）===")
both_wrong = [c for c in claim_cases if tea.get(c["qid"]) and 
              (tea[c["qid"]].get("trajectory",{}).get("ranking",[{}])[0].get("candidate") or
               tea[c["qid"]].get("trajectory",{}).get("ranking",[{}])[0].get("answer_id")) == c["stu"]]
print(f"数量: {len(both_wrong)}")
for c in both_wrong[:10]:
    print(f"  Q{c['qid']} gold={c['gold']} stu={c['stu']} sp={c['stu_p']} | {c['title'][:45]}")
    print(f"    断言: {c['gold_reason'][:80]}")
