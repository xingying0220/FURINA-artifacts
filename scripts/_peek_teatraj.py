import json
with open("/root/autodl-tmp/teacher_trajectories_t3_retrieval.jsonl") as f:
    t = json.loads(f.readline())
traj = t.get("trajectory", {})
print("trajectory type:", type(traj).__name__)
if isinstance(traj, dict):
    print("trajectory keys:", list(traj.keys()))
    for k in list(traj.keys())[:6]:
        v = traj[k]
        print(f"  {k}: type={type(v).__name__}", json.dumps(v, ensure_ascii=False)[:200])
elif isinstance(traj, list):
    print("trajectory list len:", len(traj))
    for i, item in enumerate(traj[:3]):
        print(f"  [{i}]:", json.dumps(item, ensure_ascii=False)[:200])
