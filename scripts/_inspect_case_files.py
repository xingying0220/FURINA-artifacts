import json

def head(p, n=1, trunc=1800):
    try:
        with open(p) as f:
            for i, line in enumerate(f):
                if i >= n:
                    break
                d = json.loads(line)
                print("=", p)
                print("keys:", list(d.keys()))
                s = json.dumps(d, ensure_ascii=False)
                print(s[:trunc])
                print()
    except Exception as e:
        print(p, "ERR", e)

def count(p):
    try:
        n = 0
        with open(p) as f:
            for _ in f:
                n += 1
        print(p, "lines:", n)
    except Exception as e:
        print(p, "ERR", e)

for p in [
    "/root/autodl-tmp/student_t3ret_retrieval_val_results.jsonl",
    "/root/autodl-tmp/val_payloads.jsonl",
    "/root/autodl-tmp/teacher_trajectories_t3ret_correct.jsonl",
    "/root/autodl-tmp/best_crowd_case.json",
]:
    count(p)
    head(p)
