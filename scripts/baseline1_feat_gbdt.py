#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Baseline 1: 特征工程 + LightGBM（Ponzanelli 风格 SO answer quality 特征）

- 官方 split: multi_train/val/test_pairs.parquet
- 特征不含 Score（模拟无 accepted/无票数场景）
- pointwise 二分类 -> 每题选 P(accepted) 最高候选 -> top1 acc
- 分场景评测: 零票/同票/唯一最高（场景判定用 Score，但特征不用）
"""
import re
import math
import numpy as np
import pandas as pd
import lightgbm as lgb

BASE = r"d:\SO\stackoverflow_agree_disagree_2years"
PARQUETS = [f"{BASE}\\2024.parquet", f"{BASE}\\2025.parquet", f"{BASE}\\2026.parquet"]
TAG_RE = re.compile(r"<([^<>]+)>")


def strip_html(s):
    s = re.sub(r"<[^>]+>", " ", str(s))
    return re.sub(r"\s+", " ", s).strip().lower()


def text_feats(body):
    b = str(body)
    n_code = len(re.findall(r"<code>", b))
    n_link = len(re.findall(r"<a\s+href", b, flags=re.I))
    n_img = len(re.findall(r"<img", b, flags=re.I))
    text = strip_html(b)
    return len(b), len(text.split()), n_code, n_link, n_img


def build_author_stats(df_train):
    g = df_train.groupby("OwnerUserId" if "OwnerUserId" in df_train.columns else "AnswerOwnerUserId")["label"]
    stats = g.agg(["count", "mean"]).rename(columns={"count": "author_n_answers", "mean": "author_acc_rate"})
    return stats


def main():
    print("loading multi_splits...", flush=True)
    tr = pd.read_parquet(f"{BASE}\\multi_splits\\multi_train_pairs.parquet")
    va = pd.read_parquet(f"{BASE}\\multi_splits\\multi_val_pairs.parquet")
    te = pd.read_parquet(f"{BASE}\\multi_splits\\multi_test_pairs.parquet")
    print(f"train={len(tr)} val={len(va)} test={len(te)}", flush=True)

    # 原始 parquet: question body/title + 答案 comment count + 答案作者
    print("loading raw parquets for question bodies & comment counts...", flush=True)
    qid2body, qid2title = {}, {}
    aid2comment, aid2owner = {}, {}
    for pq in PARQUETS:
        df = pd.read_parquet(pq, columns=["Id", "PostTypeId", "Body", "Title", "CommentCount", "OwnerUserId"])
        qs = df[df["PostTypeId"] == 1]
        for _, r in qs.iterrows():
            qid2body[int(r["Id"])] = str(r["Body"])
            qid2title[int(r["Id"])] = str(r["Title"])
        ans = df[df["PostTypeId"] == 2]
        for _, r in ans.iterrows():
            aid2comment[int(r["Id"])] = int(r["CommentCount"])
            aid2owner[int(r["Id"])] = r["OwnerUserId"]
        del df
    print(f"questions={len(qid2body)} answers={len(aid2comment)}", flush=True)

    def prep(df, author_stats=None, is_train=False):
        df = df.copy()
        df["AnswerOwnerUserId"] = df["AnswerId"].map(aid2owner)
        # 文本特征
        tf = df["AnswerBody"].apply(text_feats)
        df["body_len_chars"] = tf.apply(lambda x: x[0])
        df["body_len_words"] = tf.apply(lambda x: x[1])
        df["code_count"] = tf.apply(lambda x: x[2])
        df["link_count"] = tf.apply(lambda x: x[3])
        df["img_count"] = tf.apply(lambda x: x[4])
        # 响应时间
        dt = (df["AnswerCreationDate"] - df["QuestionCreationDate"]).dt.total_seconds() / 60.0
        df["response_time_min"] = np.log1p(dt.clip(lower=0))
        # 评论数
        df["comment_count"] = df["AnswerId"].map(aid2comment).fillna(0)
        # 同题相对特征
        grp = df.groupby("QuestionId")["body_len_words"]
        df["len_ratio"] = df["body_len_words"] / grp.transform("mean").clip(lower=1)
        df["n_candidates"] = grp.transform("count")
        # 位置
        df = df.sort_values(["QuestionId", "AnswerCreationDate"])
        df["answer_position"] = df.groupby("QuestionId").cumcount()
        # QA token 重叠
        def overlap(row):
            qid = int(row["QuestionId"])
            qtext = strip_html(qid2title.get(qid, "")) + " " + strip_html(qid2body.get(qid, ""))[:3000]
            qtok = set(qtext.split())
            atok = set(strip_html(row["AnswerBody"]).split())
            if not qtok or not atok:
                return 0.0
            return len(qtok & atok) / min(len(qtok), len(atok))
        df["qa_overlap"] = df.apply(overlap, axis=1)
        # 作者统计
        if is_train:
            author_stats = build_author_stats(df)
        stats = author_stats if author_stats is not None else build_author_stats(df)
        df["author_n_answers"] = df["AnswerOwnerUserId"].map(stats["author_n_answers"]).fillna(0)
        df["author_acc_rate"] = df["AnswerOwnerUserId"].map(stats["author_acc_rate"]).fillna(0.0)
        return df, author_stats

    tr_f, astat = prep(tr, is_train=True)
    va_f, _ = prep(va, astat)
    te_f, _ = prep(te, astat)

    FEATURES = ["body_len_chars", "body_len_words", "code_count", "link_count", "img_count",
                "response_time_min", "comment_count", "len_ratio", "n_candidates",
                "answer_position", "qa_overlap", "author_n_answers", "author_acc_rate"]

    print("training lightgbm...", flush=True)
    model = lgb.LGBMClassifier(n_estimators=600, learning_rate=0.05, num_leaves=63,
                               min_child_samples=40, subsample=0.9, colsample_bytree=0.9,
                               random_state=42, n_jobs=-1, verbose=-1)
    model.fit(tr_f[FEATURES], tr_f["label"],
              eval_set=[(va_f[FEATURES], va_f["label"])],
              callbacks=[lgb.early_stopping(50, verbose=False)])
    print(f"best_iter={model.best_iteration_}", flush=True)

    # 特征重要性
    imp = sorted(zip(FEATURES, model.feature_importances_), key=lambda x: -x[1])
    print("\nfeature importance:")
    for f, v in imp:
        print(f"  {f}: {v}")

    # 评测函数
    def eval_top1(df, name):
        df = df.copy()
        df["prob"] = model.predict_proba(df[FEATURES])[:, 1]
        df = df.sort_values(["prob", "AnswerId"], ascending=[False, True])
        top = df.groupby("QuestionId").first().reset_index()
        top["correct"] = (top["AnswerId"] == top["AcceptedAnswerId"]).astype(int)
        acc = top["correct"].mean()
        # 分场景（用 AnswerScore 判定，特征未用）
        def scen(g):
            mx = g.max()
            if mx == 0:
                return "zero"
            return "tied" if (g == mx).sum() > 1 else "unique"
        sc = 0  # placeholder
        top2 = df.groupby("QuestionId").agg(
            AnswerId=("AnswerId", "first"),
            AcceptedAnswerId=("AcceptedAnswerId", "first"),
            max_score=("AnswerScore", "max"),
            n_max=("AnswerScore", lambda g: (g == g.max()).sum())).reset_index()
        top2["correct"] = (top2["AnswerId"] == top2["AcceptedAnswerId"]).astype(int)
        top2["scene"] = np.where(top2["max_score"] == 0, "zero",
                          np.where(top2["n_max"] > 1, "tied", "unique"))
        print(f"\n=== {name}: top1 acc = {acc:.4f} ({top['correct'].sum()}/{len(top)}) ===")
        for s, g in top2.groupby("scene"):
            print(f"  {s}: {g['correct'].mean():.4f} ({g['correct'].sum()}/{len(g)})")
        return acc

    eval_top1(va_f, "val")
    eval_top1(te_f, "test")

    te_f["prob"] = model.predict_proba(te_f[FEATURES])[:, 1]
    te_f[["QuestionId", "AnswerId", "prob"]].to_csv(f"{BASE}\\baseline1_test_probs.csv", index=False)
    print("\nsaved: baseline1_test_probs.csv")


if __name__ == "__main__":
    main()
