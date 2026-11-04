import json

# 加载10个案例
with open(r"d:\SO\stackoverflow_agree_disagree_2years\scripts\high_conf_wrong_cases.jsonl", encoding="utf-8") as f:
    cases = {c["QuestionId"]: c for c in (json.loads(l) for l in f)}

# 加载教师val轨迹
tea = {}
with open(r"d:\SO\stackoverflow_agree_disagree_2years\scripts\teacher_val_trajectories.jsonl", encoding="utf-8") as f:
    for line in f:
        t = json.loads(line)
        tea[t["QuestionId"]] = t

# 先看本地有没有这个文件
import os
print("local teacher_val exists:", os.path.exists(r"d:\SO\stackoverflow_agree_disagree_2years\scripts\teacher_val_trajectories.jsonl"))
