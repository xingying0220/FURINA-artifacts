"""构建无 accepted 评测集：从 parquet 抽 1000 题（分层抽样）
覆盖 AnswerCount 2/3/4/≥5，每题含 question body + candidates + scores
"""
import pandas as pd
import numpy as np
import json
import random

random.seed(42)

print("loading parquets...", flush=True)
dfs = []
for pq in ["/root/autodl-tmp/data/2024.parquet",
           "/root/autodl-tmp/data/2025.parquet",
           "/root/autodl-tmp/data/2026.parquet"]:
    dfs.append(pd.read_parquet(pq, columns=["Id", "PostTypeId", "AcceptedAnswerId",
                                            "Score", "Body", "Title", "Tags",
                                            "ParentId", "AnswerCount"]))
df = pd.concat(dfs, ignore_index=True)
print(f"  total: {len(df)}", flush=True)

# 问题行
qdf = df[df["PostTypeId"] == 1].copy()
qdf_no_acc = qdf[qdf["AcceptedAnswerId"].isna() & (qdf["AnswerCount"] >= 2)].copy()
print(f"  无 accepted 且 >=2 答案的问题: {len(qdf_no_acc)}", flush=True)

# 分层抽样：2/3/4/≥5 各抽 250 题
def bucket(n):
    if n == 2: return "2"
    if n == 3: return "3"
    if n == 4: return "4"
    return "5+"

qdf_no_acc["bucket"] = qdf_no_acc["AnswerCount"].apply(bucket)
print("  bucket 分布:", qdf_no_acc["bucket"].value_counts().to_dict(), flush=True)

sampled_qs = []
for b in ["2", "3", "4", "5+"]:
    sub = qdf_no_acc[qdf_no_acc["bucket"] == b]
    n = min(250, len(sub))
    sampled = sub.sample(n=n, random_state=42)
    sampled_qs.append(sampled)
    print(f"  bucket {b}: 抽 {n}/{len(sub)}", flush=True)

qdf_sample = pd.concat(sampled_qs, ignore_index=True)
print(f"  抽样合计: {len(qdf_sample)}", flush=True)

# 这些问题的 Id
target_qids = set(qdf_sample["Id"].tolist())

# 答案
adf = df[df["ParentId"].isin(target_qids)].copy()
print(f"  对应答案数: {len(adf)}", flush=True)

# 按问题分组构建 payload
out = []
for qid, qrow in qdf_sample.iterrows():
    qid_val = qrow["Id"]
    answers = adf[adf["ParentId"] == qid_val].sort_values("Score", ascending=False)
    if len(answers) < 2:
        continue
    cand_map = {}
    for i, (_, arow) in enumerate(answers.iterrows()):
        cand_map[chr(ord("A") + i)] = int(arow["Id"])

    payload = {
        "QuestionId": int(qid_val),
        "question_title": qrow["Title"],
        "question_body": qrow["Body"],
        "tags": qrow["Tags"],
        "answer_count": int(qrow["AnswerCount"]),
        "cand_map": cand_map,
        "answer_bodies": {chr(ord("A") + i): arow["Body"]
                          for i, (_, arow) in enumerate(answers.iterrows())},
        "answer_scores": {chr(ord("A") + i): int(arow["Score"])
                          for i, (_, arow) in enumerate(answers.iterrows())},
    }
    out.append(payload)

OUT_PATH = "/root/autodl-tmp/no_accepted_eval_1000.jsonl"
with open(OUT_PATH, "w", encoding="utf-8") as f:
    for p in out:
        f.write(json.dumps(p, ensure_ascii=False) + "\n")
print(f"\nWrote {len(out)} payloads to {OUT_PATH}", flush=True)
print(f"  AnswerCount 分布: 2={sum(1 for p in out if p['answer_count']==2)}, "
      f"3={sum(1 for p in out if p['answer_count']==3)}, "
      f"4={sum(1 for p in out if p['answer_count']==4)}, "
      f"5+={sum(1 for p in out if p['answer_count']>=5)}", flush=True)

# 票数失效统计
zero = sum(1 for p in out if max(p["answer_scores"].values()) == 0)
tied = 0
for p in out:
    scores = list(p["answer_scores"].values())
    mx = max(scores)
    if mx > 0 and scores.count(mx) > 1:
        tied += 1
print(f"  零票题: {zero} ({zero/len(out)*100:.1f}%)", flush=True)
print(f"  同票题: {tied} ({tied/len(out)*100:.1f}%)", flush=True)
print(f"  票数失效合计: {zero+tied} ({(zero+tied)/len(out)*100:.1f}%)", flush=True)
