import json

path = "/root/autodl-tmp/student_A4v2_dev_results.jsonl"
n = 0
correct = 0
disputed = 0
stu_p_dist = {}
with open(path) as f:
    for line in f:
        r = json.loads(line)
        n += 1
        if r.get("correct"):
            correct += 1
        if r.get("disputed"):
            disputed += 1
        ranking = r.get("a4_ranking") or []
        if ranking:
            p = ranking[0].get("p_best", 0)
            try:
                p = float(p)
            except Exception:
                p = 0
        else:
            p = 0
        if p >= 0.9:
            k = ">=0.9"
        elif p >= 0.7:
            k = "0.7-0.9"
        elif p >= 0.55:
            k = "0.55-0.7"
        else:
            k = "<0.55"
        stu_p_dist[k] = stu_p_dist.get(k, 0) + 1

print(f"n={n} correct={correct} acc={correct/n:.4f}")
print(f"disputed={disputed} rate={disputed/n:.4f}")
print("stu_p dist:", stu_p_dist)
