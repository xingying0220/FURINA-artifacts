import json, re

# 加载学生结果，检查A4为空的案例的a4_preview
STU_FILE = r"d:\SO\stackoverflow_agree_disagree_2years\scripts\all_wrong_cases.json"
with open(STU_FILE, encoding="utf-8") as f:
    cases = json.load(f)

# 需要服务器上的原始学生结果来看a4_preview
# 先统计stu_p=0的案例
zero = [c for c in cases if c["stu_p"] == 0]
print(f"stu_p=0 案例数: {len(zero)}")

# 从服务器下载原始学生结果的a4_preview来诊断
# 先写服务器脚本
server_script = '''
import json
STU_FILE = "/root/autodl-tmp/student_t3ret_retrieval_val_results.jsonl"
zero_qids = %s
zero_qids = set(str(q) for q in zero_qids)
samples = []
with open(STU_FILE) as f:
    for line in f:
        r = json.loads(line)
        if str(r["QuestionId"]) in zero_qids:
            a4p = r.get("a4_preview", "")
            samples.append({
                "qid": r["QuestionId"],
                "a4_preview_len": len(a4p),
                "a4_preview_head": a4p[:200],
                "status": r.get("status"),
                "a4_ok": r.get("a4_ok"),
            })
            if len(samples) >= 20:
                break
for s in samples:
    print(f"Q{s['qid']} status={s['status']} a4_ok={s['a4_ok']} len={s['a4_preview_len']}")
    print(f"  head: {s['a4_preview_head'][:150]}")
    print()
''' % [c["qid"] for c in zero[:30]]

with open(r"d:\SO\stackoverflow_agree_disagree_2years\scripts\_diag_zero_a4.py", "w") as f:
    f.write(server_script)
print("服务器脚本已生成")
