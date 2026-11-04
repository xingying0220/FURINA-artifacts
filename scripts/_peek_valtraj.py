import json
# 检查 teacher_val_trajectories.jsonl 结构
with open("/root/autodl-tmp/teacher_val_trajectories.jsonl") as f:
    t = json.loads(f.readline())
print("keys:", list(t.keys()))
traj = t.get("trajectory", {})
if isinstance(traj, dict):
    print("traj keys:", list(traj.keys()))
else:
    print("traj type:", type(traj).__name__)
# 检查是否含 val 的 qid
print("sample qid:", t.get("QuestionId"))
