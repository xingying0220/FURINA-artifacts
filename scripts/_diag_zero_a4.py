
import json
STU_FILE = "/root/autodl-tmp/student_t3ret_retrieval_val_results.jsonl"
zero_qids = [79854149, 79124153, 79922267, 79783246, 79900105, 79039055, 79279067, 79645411, 79700910, 79780715, 78978659, 79228636, 79525289, 79432928, 79273614, 79555705, 79245629, 79364089, 79246346, 78978736, 79495075, 79627269, 79157362, 79074538, 79126825, 79620904, 79207807, 79031135, 79067646, 79400236]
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
