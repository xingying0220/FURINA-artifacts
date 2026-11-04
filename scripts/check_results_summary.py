import json
err = 0
total = 0
correct = 0
vote_correct = 0
empty_top1 = 0
with open("/root/autodl-tmp/a4_votes_full_results.jsonl") as f:
    for line in f:
        r = json.loads(line)
        total += 1
        if "error" in r:
            err += 1
        if r.get("correct"):
            correct += 1
        if r.get("vote_correct"):
            vote_correct += 1
        if not r.get("top1"):
            empty_top1 += 1

print(f"total={total} err={err} empty_top1={empty_top1}")
print(f"a4_correct={correct} a4_acc={correct/total:.4f}")
print(f"vote_correct={vote_correct} vote_acc={vote_correct/total:.4f}")
