import pandas as pd
import numpy as np

# 加载 3 个 parquet
print("loading parquets...", flush=True)
dfs = []
for pq in ["/root/autodl-tmp/data/2024.parquet",
           "/root/autodl-tmp/data/2025.parquet",
           "/root/autodl-tmp/data/2026.parquet"]:
    dfs.append(pd.read_parquet(pq, columns=["Id", "PostTypeId", "AcceptedAnswerId",
                                            "Score", "ParentId", "AnswerCount"]))
df = pd.concat(dfs, ignore_index=True)
print(f"  total rows: {len(df)}", flush=True)

# 问题行：PostTypeId==1
qdf = df[df["PostTypeId"] == 1].copy()
print(f"  questions: {len(qdf)}", flush=True)

# 无 accepted 且 AnswerCount >= 2 的题
qdf_no_acc = qdf[qdf["AcceptedAnswerId"].isna() & (qdf["AnswerCount"] >= 2)].copy()
print(f"  无 accepted 且 >=2 答案: {len(qdf_no_acc)}", flush=True)
print(f"    AnswerCount 分布: 2={ (qdf_no_acc['AnswerCount']==2).sum() }, "
      f"3={ (qdf_no_acc['AnswerCount']==3).sum() }, "
      f"4={ (qdf_no_acc['AnswerCount']==4).sum() }, "
      f">=5={ (qdf_no_acc['AnswerCount']>=5).sum() }", flush=True)

# 这些问题的 Id 集合
target_qids = set(qdf_no_acc["Id"].tolist())

# 答案行：ParentId 在目标问题集
adf = df[df["ParentId"].isin(target_qids)].copy()
print(f"  answers to these questions: {len(adf)}", flush=True)

# 按问题分组算 Score
zero_q = 0
tied_q = 0
clear_q = 0
total_q = 0

# 用 groupby 一次算好
g = adf.groupby("ParentId")["Score"]
max_score_per_q = g.max()
count_per_q = g.size()

# 算 tied：max_score > 0 且 max_score 出现次数 > 1
# 用 apply
def classify(scores_series):
    max_s = scores_series.max()
    if max_s == 0:
        return "zero"
    elif (scores_series == max_s).sum() > 1:
        return "tied"
    else:
        return "clear"

print("classifying...", flush=True)
cls = g.apply(classify)
counts = cls.value_counts()
zero_q = counts.get("zero", 0)
tied_q = counts.get("tied", 0)
clear_q = counts.get("clear", 0)
total_q = zero_q + tied_q + clear_q

print()
print(f"=== 无 accepted + >=2 答案的问题（共 {total_q} 题）===")
print(f"  零票题（max score == 0）:           {zero_q}  ({zero_q/total_q*100:.1f}%)")
print(f"  同票题（非零但有并列最高）:          {tied_q}  ({tied_q/total_q*100:.1f}%)")
print(f"  唯一最高票（票数有指向）:            {clear_q}  ({clear_q/total_q*100:.1f}%)")
print(f"  票数失效合计（零+同票）:            {zero_q+tied_q}  ({(zero_q+tied_q)/total_q*100:.1f}%)")
print()
print(f"对比: 我们 trajectory 数据集中票数失效占比 31.2%")
