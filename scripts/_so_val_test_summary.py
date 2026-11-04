import json, math

def load(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]

def binom_two(k, n):
    if n == 0:
        return 1.0
    pk = math.comb(n, k) / 2 ** n
    return min(1.0, sum(math.comb(n, i) / 2 ** n for i in range(n + 1)
                       if math.comb(n, i) / 2 ** n <= pk + 1e-15))

out = {}
for name, path in [("val", "/root/autodl-tmp/student_combo_dev_results.jsonl"),
                   ("test", "/root/autodl-tmp/student_combo_test_results.jsonl")]:
    rows = load(path)
    ok = [r for r in rows if r.get("status") == "ok"]
    s = sum(1 for r in ok if r["student_top_letter"] == r["gold_letter"])
    v = sum(1 for r in ok if r.get("vote_top_letter") == r["gold_letter"])
    n10 = sum(1 for r in ok if r["student_top_letter"] == r["gold_letter"]
              and r.get("vote_top_letter") != r["gold_letter"])
    n01 = sum(1 for r in ok if r["student_top_letter"] != r["gold_letter"]
              and r.get("vote_top_letter") == r["gold_letter"])
    routed = sum(1 for r in ok if r.get("routed"))
    disputed = sum(1 for r in ok if r.get("disputed"))
    out[name] = {
        "n_rows": len(rows), "n_ok": len(ok), "n_correct": s,
        "acc": s / len(ok), "vote_acc": v / len(ok),
        "n01": n01, "n10": n10, "sign_p": binom_two(min(n01, n10), n01 + n10),
        "routed_rate": routed / len(ok), "disputed_rate": disputed / len(ok),
        "error_rate": 1 - len(ok) / len(rows),
    }
print(json.dumps(out, indent=1))
json.dump(out, open("/root/autodl-tmp/a5gen/so_val_test_summary.json", "w"), indent=1)
