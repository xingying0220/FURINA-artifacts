import json, sys
# Check A3 SFT training data
path = "/root/autodl-tmp/sft_data_t1_a3fix/A3_train.jsonl"
try:
    with open(path) as f:
        r = json.loads(f.readline())
    print("=== SYSTEM ===")
    print(r["messages"][0]["content"][:300])
    print("\n=== TARGET ===")
    print(r["messages"][1]["content"][:300])
except Exception as e:
    print(f"Error: {e}")

# Check what eval A3 actually outputs - look at a few a4_preview where a3 failed
print("\n\n=== Failed A3 samples (a4_preview) ===")
n = 0
with open("/root/autodl-tmp/student_t1_a3fix_val_results_200.jsonl") as f:
    for line in f:
        r = json.loads(line)
        if not r.get("a3_ok") and n < 5:
            n += 1
            print(f"Q{r['QuestionId']}: {r.get('a4_preview','')[:200]}")
