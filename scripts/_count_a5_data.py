import pandas as pd

total_single_accepted = 0
total_single_accepted_pos = 0
per_year = {}

qs_all = []
for year in [2024, 2025, 2026]:
    pq = f"/root/autodl-tmp/data/{year}.parquet"
    df = pd.read_parquet(pq, columns=["Id", "PostTypeId", "AcceptedAnswerId",
                                       "Score", "Body", "Title", "AnswerCount", "ParentId"])
    qs = df[df.PostTypeId == 1]
    ans = df[df.PostTypeId == 2]
    ans_by_parent = ans.groupby("ParentId").agg(
        n=("Id", "count"), max_score=("Score", "max"))
    # 单答案题
    one = qs[qs.AnswerCount == 1]
    # 且已采纳（AcceptedAnswerId 非空）
    acc = one[one.AcceptedAnswerId.notna()]
    # 该答案确实存在于 answers 表
    ans_ids = set(ans.Id)
    acc = acc[acc.AcceptedAnswerId.isin(ans_ids)]
    # 答案 score>0 的子集
    acc_pos = acc.copy()
    # map: question.Id -> answer score via answers
    ans_score = ans.set_index("Id")["Score"]
    acc_pos = acc_pos[acc_pos.AcceptedAnswerId.map(ans_score).fillna(-1) > 0]
    per_year[year] = (len(qs), len(one), len(acc), len(acc_pos))
    total_single_accepted += len(acc)
    total_single_accepted_pos += len(acc_pos)
    print(f"{year}: questions={len(qs)}, single-answer={len(one)}, "
          f"single+accepted={len(acc)}, single+accepted+score>0={len(acc_pos)}")

print(f"\nTOTAL single+accepted: {total_single_accepted}")
print(f"TOTAL single+accepted+score>0: {total_single_accepted_pos}")

# 排除已用于仲裁数据集的题（multi splits）
import os
split_ids = set()
for f in ["multi_train_pairs.parquet", "multi_val_pairs.parquet", "multi_test_pairs.parquet"]:
    p = f"/root/autodl-tmp/multi_splits/{f}"
    if os.path.exists(p):
        d = pd.read_parquet(p, columns=["QuestionId"])
        split_ids.update(d.QuestionId.astype(int))
    print(f, os.path.exists(p), len(split_ids))

print(f"\narbitration split question ids: {len(split_ids)}")
