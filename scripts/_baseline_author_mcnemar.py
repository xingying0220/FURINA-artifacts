#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""baseline1 作者特征：McNemar 配对检验

与 _baseline_author_ablation.py 同款特征构造，额外做：
  1. 早停版 FULL vs NOAUTH 的 McNemar（val/test，val 版标注为乐观偏置）
  2. 固定树数版（n_estimators=200，不用 val 早停）FULL vs NOAUTH 的 McNemar
     —— 消除"FULL 18 棵 / NOAUTH 74 棵"的早停不对称
  3. 分场景（zero/tied/unique）的 McNemar，看作者特征是否特地在零票段有害
"""
import re
import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.stats import binomtest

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
            stats = df.groupby("AnswerOwnerUserId")["label"].agg(["count", "mean"]).rename(
                columns={"count": "author_n_answers", "mean": "author_acc_rate"})
            author_stats = stats
        stats = author_stats
        df["author_n_answers"] = df["AnswerOwnerUserId"].map(stats["author_n_answers"]).fillna(0)
        df["author_acc_rate"] = df["AnswerOwnerUserId"].map(stats["author_acc_rate"]).fillna(0.0)
        return df, author_stats

    tr_f, astat = prep(tr, is_train=True)
    va_f, _ = prep(va, astat)
    te_f, _ = prep(te, astat)
    print(f"author 覆盖: val {100*(va_f.author_n_answers>0).mean():.1f}%  "
          f"test {100*(te_f.author_n_answers>0).mean():.1f}%", flush=True)

    # 场景标签（用票数判定，只在评测时用）
    def scene_map(df):
        g = df.groupby("QuestionId").agg(mx=("AnswerScore", "max"),
                                         nmax=("AnswerScore", lambda s: (s == s.max()).sum())).reset_index()
        g["scene"] = np.where(g.mx == 0, "zero", np.where(g.nmax > 1, "tied", "unique"))
        return dict(zip(g["QuestionId"], g["scene"]))

    scene = {"val": scene_map(va_f), "test": scene_map(te_f)}

    def top1(df, tag, prob):
        d = df.copy()
        d["prob"] = prob
        d = d.sort_values(["prob", "AnswerId"], ascending=[False, True])
        t = d.groupby("QuestionId").first().reset_index()
        t["correct"] = (t["AnswerId"] == t["AcceptedAnswerId"]).astype(int)
        t["scene"] = t["QuestionId"].map(scene[tag])
        return dict(zip(t["QuestionId"], t["correct"])), t

    store = {}
    sc = {}

    def fit_and_store(tag, df, name, feats, early_stop):
        m = lgb.LGBMClassifier(n_estimators=600 if early_stop else 200, learning_rate=0.05,
                               num_leaves=63, min_child_samples=40, subsample=0.9,
                               colsample_bytree=0.9, random_state=42, n_jobs=-1, verbose=-1)
        if early_stop:
            m.fit(tr_f[feats], tr_f["label"], eval_set=[(va_f[feats], va_f["label"])],
                  callbacks=[lgb.early_stopping(50, verbose=False)])
            bi = m.best_iteration_
        else:
            m.fit(tr_f[feats], tr_f["label"])
            bi = 200
        d = va_f if tag == "val" else te_f
        pred, t = top1(d, tag, m.predict_proba(d[feats])[:, 1])
        store[(tag, name)] = pred
        sc[(tag, name)] = dict(zip(t["QuestionId"], t["scene"]))
        acc = sum(pred.values()) / len(pred)
        print(f"  [{tag}] {name:22s} best_iter={bi:3d}  acc={acc:.4f} ({sum(pred.values())}/{len(pred)})",
              flush=True)

    def mcnemar(tag, a_name, b_name, subset=None):
        a, b = store[(tag, a_name)], store[(tag, b_name)]
        qs = sorted(set(a) & set(b))
        if subset:
            qs = [q for q in qs if sc[(tag, a_name)][q] == subset]
        n01 = n10 = 0
        for q in qs:
            va_, vb_ = a[q], b[q]
            if va_ and not vb_:
                n01 += 1
            elif vb_ and not va_:
                n10 += 1
        n = n01 + n10
        p = 1.0 if n == 0 else binomtest(min(n01, n10), n, 0.5).pvalue
        acca = sum(a[q] for q in qs) / len(qs)
        accb = sum(b[q] for q in qs) / len(qs)
        tagtxt = f"{tag}{'/'+subset if subset else ''}"
        print(f"  {tagtxt:14s} {a_name} vs {b_name}: {acca:.4f} vs {accb:.4f}  "
              f"Δ={100*(acca-accb):+.2f}pp  ({a_name}+{n01}/{n10}-)  p={p:.3f}")
        return p

    print("\n[A] 早停版（best_iter 由 val 选出）")
    for tag in ["val", "test"]:
        fit_and_store(tag, None, "FULL_es", FULL, True)
        fit_and_store(tag, None, "NOAUTH_es", NOAUTH, True)

    print("\n[B] 固定树数版（200 棵，无 val 早停 —— 消除早停不对称）")
    for tag in ["val", "test"]:
        fit_and_store(tag, None, "FULL_fix", FULL, False)
        fit_and_store(tag, None, "NOAUTH_fix", NOAUTH, False)

    print("\n=== McNemar: 加作者特征 vs 不加 ===")
    print(" [A] 早停版")
    for tag in ["val", "test"]:
        mcnemar(tag, "FULL_es", "NOAUTH_es")
    print(" [B] 固定树数版（推荐作为主结果）")
    for tag in ["val", "test"]:
        mcnemar(tag, "FULL_fix", "NOAUTH_fix")

    print("\n=== 分场景 McNemar（固定树数版，test）===")
    for s in ["zero", "tied", "unique"]:
        mcnemar("test", "FULL_fix", "NOAUTH_fix", subset=s)

    print("\n=== 分场景 McNemar（固定树数版，val）===")
    for s in ["zero", "tied", "unique"]:
        mcnemar("val", "FULL_fix", "NOAUTH_fix", subset=s)


if __name__ == "__main__":
    main()
