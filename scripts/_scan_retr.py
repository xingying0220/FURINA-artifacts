import json

BASE = "/root/autodl-tmp"
WANT = {"79266971", "79690550", "79165712"}

for tp in ["teacher_trajectories_t3_retrieval.jsonl", "teacher_trajectories_t3ret_v1.jsonl",
           "teacher_trajectories_t3ret.jsonl", "teacher_trajectories_t3_retrieval_v1.jsonl"]:
    try:
        hits = {}
        n = 0
        with open(f"{BASE}/{tp}") as f:
            for line in f:
                n += 1
                d = json.loads(line)
                qid = str(d.get("QuestionId"))
                if qid in WANT:
                    rc = d.get("retrieved_cases")
                    hits[qid] = (len(rc) if rc else 0, [c.get("qid") for c in (rc or [])][:3])
        print(tp, "lines:", n, "hits:", hits)
    except Exception as e:
        print(tp, "ERR", e)
