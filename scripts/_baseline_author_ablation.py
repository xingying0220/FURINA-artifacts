#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""baseline1 作者特征消融：作者元数据到底贡献多少？

复用 baseline1_feat_gbdt.py 的特征构造，跑三个模型做对照：
  FULL     : 13 特征（含 author_acc_rate / author_n_answers）
  NOAUTH   : 11 特征（去掉两个作者特征）
  AUTHONLY : 仅 2 个作者特征
外加一个无模型基线：直接用 author_acc_rate 排序取 top1。
输出 val/test 的 top1 acc 及 zero/tied/unique 分场景。
"""
import re
import numpy as np
import pandas as pd
import lightgbm as lgb

BASE = r"d:\SO\stackoverflow_agree_disagree_2years"
PARQUETS = [f"{BASE}\\2024.parquet", f"{BASE}\\2025.parquet", f"{BASE}\\2026.parquet"]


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


AUTH = ["author_n_answers", "author_acc_rate"]
FULL = ["body_len_chars", "body_len_words", "code_count", "link_count", "img_count",
        "response_time_min", "comment_count", "len_ratio", "n_candidates",
        "answer_position", "qa_overlap"] + AUTH
NOAUTH = [f for f in FULL if f not in AUTH]


def main():
    tr = pd.read_parquet(f"{BASE}\\multi_splits\\multi_train_pairs.parquet")
    va = pd.read_parquet(f"{BASE}\\multi_splits\\multi_val_pairs.parquet")
    te = pd.read_parquet(f"{BASE}\\multi_splits\\multi_test_pairs.parquet")

    qid2body, qid2title = {}, {}
    aid2comment, aid2owner = {}, {}
    for pq in PARQUETS:
        df = pd.read_parquet(pq, columns=["Id", "PostTypeId", "Body", "Title", "CommentCount", "OwnerUserId"])
        for _, r in df[df["PostTypeId"] == 1].iterrows():
            qid2body[int(r["Id"])] = str(r["Body"])
            qid2title[int(r["Id"])] = str(r["Title"])
        for _, r in df[df["PostTypeId"] == 2].iterrows():
            aid2comment[int(r["Id"])] = int(r["CommentCount"])
            aid2owner[int(r["Id"])] = r["OwnerUserId"]
        del df
    print(f"questions={len(qid2body)} answers={len(aid2comment)}", flush=True)

    def prep(df, author_stats=None, is_train=False):
        df = df.copy()
        df["AnswerOwnerUserId"] = df["AnswerId"].map(aid2owner)
        tf = df["AnswerBody"].apply(text_feats)
        df["body_len_chars"] = tf.apply(lambda x: x[0])
        df["body_len_words"] = tf.apply(lambda x: x[1])
        df["code_count"] = tf.apply(lambda x: x[2])
        df["link_count"] = tf.apply(lambda x: x[3])
        df["img_count"] = tf.apply(lambda x: x[4])
        dt = (df["AnswerCreationDate"] - df["QuestionCreationDate"]).dt.total_seconds() / 60.0
        df["response_time_min"] = np.log1p(dt.clip(lower=0))
        df["comment_count"] = df["AnswerId"].map(aid2comment).fillna(0)
        grp = df.groupby("QuestionId")["body_len_words"]
        df["len_ratio"] = df["body_len_words"] / grp.transform("mean").clip(lower=1)
        df["n_candidates"] = grp.transform("count")
        df = df.sort_values(["QuestionId", "AnswerCreationDate"])
        df["answer_position"] = df.groupby("QuestionId").cumcount()

        def overlap(row):
            qid = int(row["QuestionId"])
            qtext = strip_html(qid2title.get(qid, "")) + " " + strip_html(qid2body.get(qid, ""))[:3000]
            qtok = set(qtext.split())
            atok = set(strip_html(row["AnswerBody"]).split())
            if not qtok or not atok:
                return 0.0
            return len(qtok & atok) / min(len(qtok), len(atok))
        df["qa_overlap"] = df.apply(overlap, axis=1)

        if is_train:
            g = df.groupby("AnswerOwnerUserId")["label"]
            author_stats = g.agg(["count", "mean"]).rename(
                columns={"count": "author_n_answers", "mean": "author_acc_rate"})
        stats = author_stats if author_stats is not None else \
            df.groupby("AnswerOwnerUserId")["label"].agg(["count", "mean"]).rename(
                columns={"count": "author_n_answers", "mean": "author_acc_rate"})
        df["author_n_answers"] = df["AnswerOwnerUserId"].map(stats["author_n_answers"]).fillna(0)
        df["author_acc_rate"] = df["AnswerOwnerUserId"].map(stats["author_acc_rate"]).fillna(0.0)
        return df, author_stats

    tr_f, astat = prep(tr, is_train=True)
    va_f, _ = prep(va, astat)
    te_f, _ = prep(te, astat)
    print(f"author_acc_rate 覆盖: val {100*(va_f.author_n_answers>0).mean():.1f}%  "
          f"test {100*(te_f.author_n_answers>0).mean():.1f}%", flush=True)

    def scene_of(g):
        mx = g.max()
        return "zero" if mx == 0 else ("tied" if (g == mx).sum() > 1 else "unique")

    def report(df, label):
        df = df.copy()
        df = df.sort_values(["prob", "AnswerId"], ascending=[False, True])
        top = df.groupby("QuestionId").first().reset_index()
        top["correct"] = (top["AnswerId"] == top["AcceptedAnswerId"]).astype(int)
        g = df.groupby("QuestionId").agg(max_score=("AnswerScore", "max"),
                                        n_max=("AnswerScore", lambda s: (s == s.max()).sum())).reset_index()
        g["scene"] = np.where(g.max_score == 0, "zero", np.where(g.n_max > 1, "tied", "unique"))
        top = top.merge(g[["QuestionId", "scene"]], on="QuestionId", how="left")
        acc = top["correct"].mean()
        line = f"{label:34s} acc={acc:.4f} ({top['correct'].sum()}/{len(top)})"
        segs = "  ".join(f"{s}:{sg['correct'].mean():.4f}({sg['correct'].sum()}/{len(sg)})"
                         for s, sg in top.groupby("scene"))
        print(line)
        print(f"{'':34s} {segs}")
        return acc, top

    results = {}

    for name, feats in [("FULL(13)", FULL), ("NOAUTH(11)", NOAUTH), ("AUTHORONLY(2)", AUTH)]:
        m = lgb.LGBMClassifier(n_estimators=600, learning_rate=0.05, num_leaves=63,
                               min_child_samples=40, subsample=0.9, colsample_bytree=0.9,
                               random_state=42, n_jobs=-1, verbose=-1)
        m.fit(tr_f[feats], tr_f["label"], eval_set=[(va_f[feats], va_f["label"])],
              callbacks=[lgb.early_stopping(50, verbose=False)])
        va_f["prob"] = m.predict_proba(va_f[feats])[:, 1]
        te_f["prob"] = m.predict_proba(te_f[feats])[:, 1]
        print(f"\n--- {name}  best_iter={m.best_iteration_} ---")
        if name.startswith("FULL"):
            imp = sorted(zip(feats, m.feature_importances_), key=lambda x: -x[1])
            print("  importance: " + ", ".join(f"{f}:{v}" for f, v in imp))
        av, _ = report(va_f, f"{name} val")
        at, _ = report(te_f, f"{name} test")
        results[name] = (av, at)

    # 无模型：直接按 author_acc_rate 排序
    for df, tag in [(va_f, "val"), (te_f, "test")]:
        d = df.copy()
        d["prob"] = d["author_acc_rate"]
        report(d, f"author_acc_rate 直接排序 {tag}")

    print("\n=== 作者特征的边际贡献 (Δacc pp) ===")
    for seg in ["val", "test"]:
        i = 0 if seg == "val" else 1
        full, noauth = results["FULL(13)"][i], results["NOAUTH(11)"][i]
        print(f"{seg}: FULL-NOAUTH = {100*(full-noauth):+.2f}pp   "
              f"AUTHORONLY = {100*results['AUTHORONLY(2)'][i]:.2f}%")


if __name__ == "__main__":
    main()
