import json
# Check A3 SFT assistant target format
path = "/root/autodl-tmp/sft_data_t1_a3fix/A3_train.jsonl"
with open(path) as f:
    for i, line in enumerate(f):
        r = json.loads(line)
        msgs = r["messages"]
        # Find assistant message (last)
        assistant = msgs[-1]["content"]
        print(f"=== Sample {i} assistant target ===")
        print(assistant[:400])
        print()
        if i >= 2:
            break

# Count how many A3 targets have simplified schema
n_total = 0
n_simple = 0
n_old = 0
with open(path) as f:
    for line in f:
        r = json.loads(line)
        t = r["messages"][-1]["content"]
        n_total += 1
        try:
            d = json.loads(t)
            c = d.get("critiques", {})
            if c:
                first = list(c.values())[0]
                if isinstance(first, dict) and "score" in first and "scores" not in first:
                    n_simple += 1
                elif isinstance(first, dict) and "scores" in first:
                    n_old += 1
        except:
            pass
print(f"\nTotal={n_total} simplified={n_simple} old_6dim={n_old} other={n_total-n_simple-n_old}")
