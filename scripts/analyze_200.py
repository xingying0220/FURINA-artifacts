import json
a1=a2=a3=a4=0; total=0
a3_fail_a4_fail=0
a3_ok_a4_fail=0
with open("/root/autodl-tmp/student_t1_a3fix_val_results_200.jsonl") as f:
    for line in f:
        r=json.loads(line)
        total+=1
        if r.get("a1_ok"): a1+=1
        if r.get("a2_ok"): a2+=1
        if r.get("a3_ok"): a3+=1
        if r.get("a4_ok"): a4+=1
        if not r.get("a3_ok") and not r.get("a4_ok"): a3_fail_a4_fail+=1
        if r.get("a3_ok") and not r.get("a4_ok"): a3_ok_a4_fail+=1
print(f"total={total} a1_ok={a1} a2_ok={a2} a3_ok={a3} a4_ok={a4}")
print(f"a3_ok_rate={100*a3/total:.1f}% a4_ok_rate={100*a4/total:.1f}%")
print(f"a3_fail->a4_fail={a3_fail_a4_fail} a3_ok->a4_fail={a3_ok_a4_fail}")
