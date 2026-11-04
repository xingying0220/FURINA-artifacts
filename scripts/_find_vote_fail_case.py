import json, re
import pandas as pd

BASE = "/root/autodl-tmp"

# ---- parquet: votes ----
dfs = [pd.read_parquet(f"{BASE}/data/{y}.parquet") for y in (2024, 2025, 2026)]
df = pd.concat(dfs, ignore_index=True)
print("cols:", list(df.columns)[:20])
q_df = df[df["PostTypeId"] == 1] if "PostTypeId" in df.columns else None
a_df = df[df["PostTypeId"] == 2] if "PostTypeId" in df.columns else None
print("rows q/a:", len(q_df), len(a_df))

# val qids
payloads = {}
with open(f"{BASE}/val_payloads.jsonl") as f:
    for line in f:
        d = json.loads(line)
        payloads[str(d["QuestionId"])] = d

student = {}
with open(f"{BASE}/student_t3ret_retrieval_val_results.jsonl") as f:
    for line in f:
        d = json.loads(line)
        if d.get("status") == "ok":
            student[str(d["QuestionId"])] = d

teacher_ok = set()
for tp in ["teacher_trajectories_t3ret_correct.jsonl", "teacher_val_trajectories.jsonl",
           "teacher_trajectories_correct.jsonl"]:
    try:
        with open(f"{BASE}/{tp}") as f:
            for line in f:
                d = json.loads(line)
                if d.get("status") == "ok" and d.get("gold_agreement"):
                    teacher_ok.add(str(d["QuestionId"]))
    except Exception as e:
        print(tp, "ERR", e)

a_scores = a_df.set_index("Id")["Score"].to_dict()
q_rows = q_df.set_index("Id")

def others_max(votes, gold):
    return max(v for k, v in votes.items() if k != gold)

cands_found = []
for qid, p in payloads.items():
    s = student.get(qid)
    if not s or not s.get("correct") or s.get("disputed"):
        continue
    if not p.get("accepted") or not p.get("gold_letter"):
        continue
    if qid not in teacher_ok:
        continue
    cmap = p["cand_map"]
    if not (2 <= len(cmap) <= 3):
        continue
    votes = {}
    for L, aid in cmap.items():
        votes[L] = int(a_scores.get(aid, 0))
    gold = p["gold_letter"]
    others = {L: v for L, v in votes.items() if L != gold}
    if not others:
        continue
    top_other = max(others.values())
    top_other_letter = max(others, key=others.get)
    if votes[gold] >= top_other:
        continue  # 票数能判对，不要
    rank = s.get("a4_ranking") or []
    pb = {r["candidate"]: r["p_best"] for r in rank}
    margin = max(pb.values()) - sorted(pb.values())[-2] if len(pb) >= 2 else 0
    score = (1 if votes[gold] == 0 else 0, top_other, margin)
    cands_found.append((score, qid, votes, gold, top_other_letter, margin,
                        pb, s.get("n_retrieved_cases")))

cands_found.sort(key=lambda x: x[0], reverse=True)
print("\n==== TOP 15 ====")
print("debug: payloads", len(payloads), "student-ok", len(student), "teacher-ok", len(teacher_ok))
for score, qid, votes, gold, tol, margin, pb, nrc in cands_found[:15]:
    u = payloads[qid]["user"]
    title = u.split("\n")[0].replace("Title: ", "")[:80]
    tags = u.split("\n")[1][:70]
    print(f"q{qid} gold={gold}({votes[gold]}v) topOther={tol}({others_max(votes, gold)}v)"
          f" margin={margin:.2f} ret={nrc} votes={votes}")
    print(f"   {title}  {tags}")
