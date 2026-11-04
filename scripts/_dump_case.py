import json, re
import pandas as pd

BASE = "/root/autodl-tmp"
WANT = ["79266971", "79690550", "79165712"]

dfs = [pd.read_parquet(f"{BASE}/data/{y}.parquet") for y in (2024, 2025, 2026)]
df = pd.concat(dfs, ignore_index=True)
q_df = df[df["PostTypeId"] == 1].set_index("Id")
a_df = df[df["PostTypeId"] == 2].set_index("Id")

payloads = {}
with open(f"{BASE}/val_payloads.jsonl") as f:
    for line in f:
        d = json.loads(line)
        payloads[str(d["QuestionId"])] = d

student = {}
with open(f"{BASE}/student_t3ret_retrieval_val_results.jsonl") as f:
    for line in f:
        d = json.loads(line)
        student[str(d["QuestionId"])] = d

teacher = {}
import glob
for tp in ["teacher_val_trajectories.jsonl", "teacher_trajectories_t3ret_correct.jsonl",
           "teacher_trajectories_correct.jsonl", "teacher_trajectories_t3ret.jsonl",
           "teacher_trajectories.jsonl"]:
    try:
        with open(f"{BASE}/{tp}") as f:
            for line in f:
                d = json.loads(line)
                qid = str(d.get("QuestionId"))
                if d.get("status") == "ok" and d.get("gold_agreement") and qid in WANT:
                    # 优先 t3ret 版（带检索案例）
                    if "retrieved_cases" in d and d["retrieved_cases"]:
                        teacher[qid] = (tp, d)
                    elif qid not in teacher:
                        teacher[qid] = (tp, d)
    except Exception:
        pass

out = {}
for qid in WANT:
    p = payloads[qid]
    qrow = q_df.loc[int(qid)]
    cands = {}
    for L, aid in p["cand_map"].items():
        aid = int(aid)
        a = a_df.loc[aid]
        cands[L] = {"answer_id": aid, "score": int(a["Score"]),
                    "created": str(a["CreationDate"]), "body": a["Body"]}
    tp, t = teacher.get(qid, (None, None))
    out[qid] = {
        "qid": qid,
        "title": qrow["Title"], "tags": qrow["Tags"], "qscore": int(qrow["Score"]),
        "views": int(qrow["ViewCount"]), "created": str(qrow["CreationDate"]),
        "answer_count": int(qrow["AnswerCount"]), "comment_count": int(qrow["CommentCount"]),
        "qbody": qrow["Body"],
        "cand_map": p["cand_map"], "gold_letter": p["gold_letter"],
        "cands": cands,
        "teacher_src": tp,
        "teacher": t,
        "student": student.get(qid),
        "payload_user": p["user"],
    }

with open(f"{BASE}/_case_dump.json", "w") as f:
    json.dump(out, f, ensure_ascii=False, indent=1)

for qid in WANT:
    o = out[qid]
    print("=" * 80)
    print(qid, "|", o["title"], "| score", o["qscore"], "views", o["views"])
    print("tags:", o["tags"])
    print("gold:", o["gold_letter"], "teacher_src:", o["teacher_src"])
    for L, c in o["cands"].items():
        plain = re.sub(r"<[^>]+>", " ", c["body"])
        plain = " ".join(plain.split())
        print(f"  [{L}] {c['score']}v {c['created'][:10]} len={len(c['body'])}: {plain[:220]}")
    s = o["student"]
    if s:
        print("  student top:", s.get("student_top_letter"), "correct:", s.get("correct"),
              "disputed:", s.get("disputed"), "ranking:", s.get("a4_ranking"))
