import json
with open("/root/autodl-tmp/student_t3ret_retrieval_val_results.jsonl") as f:
    for line in f:
        r = json.loads(line)
        if r.get("status") != "ok":
            continue
        print("a4_preview type:", type(r.get("a4_preview")).__name__)
        print("a4_preview:", json.dumps(r.get("a4_preview"), ensure_ascii=False)[:500])
        # check teacher traj for same qid
        qid = r["QuestionId"]
        break
# also check teacher trajectory structure
print("\n--- teacher traj sample ---")
with open("/root/autodl-tmp/teacher_trajectories_t3_retrieval.jsonl") as f:
    t = json.loads(f.readline())
print("teacher keys:", list(t.keys()))
for k in ["a1","a2","a3","a4","QuestionId","gold_agreement"]:
    if k in t:
        v = t[k]
        print(f"{k}:", json.dumps(v, ensure_ascii=False)[:300])
