import json

files = [
    "/root/autodl-tmp/student_t1_val_results.jsonl",
    "/root/autodl-tmp/student_t1_a3fix_val_results.jsonl",
    "/root/autodl-tmp/student_t3ret_retrieval_val_results.jsonl",
    "/root/autodl-tmp/a4_votes_full_results.jsonl",
    "/root/autodl-tmp/no_accepted_a4_results_1000.jsonl",
]
for f in files:
    try:
        recs = [json.loads(l) for l in open(f, encoding="utf-8")]
    except Exception as e:
        print(f, "ERR", e)
        continue
    ok = [r for r in recs if r.get("status") == "ok"]
    corr = sum(1 for r in ok if r.get("correct"))
    n = len(ok)
    keys = sorted(recs[0].keys()) if recs else []
    print(f"== {f.split('/')[-1]}")
    print(f"   lines={len(recs)} ok={n} acc={corr/n:.4f}" if n else f"   lines={len(recs)} no-ok")
    print(f"   keys={keys}")
    if recs and "n_retrieved_cases" in keys:
        withret = sum(1 for r in recs if r.get("n_retrieved_cases"))
        print(f"   has n_retrieved_cases (nonzero={withret})")
