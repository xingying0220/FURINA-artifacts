#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""选无已采纳答案+多答案的演示题，打印故事摘要；--build 则为指定 qid 构建 payload"""
import json, os, re, sys, html
import pandas as pd

BASE = r'd:\SO\stackoverflow_agree_disagree_2years'
MODE = sys.argv[1] if len(sys.argv) > 1 else 'scan'
PER_CAND_CHARS = 2200
Q_BODY_CHARS = 2600


def html_to_text(raw):
    if not isinstance(raw, str):
        return ""
    s = raw
    s = re.sub(r"(?is)<pre[^>]*>(.*?)</pre>", lambda m: "\n```\n" + re.sub(r"<[^>]+>", "", m.group(1)) + "\n```\n", s)
    s = re.sub(r"(?is)<code[^>]*>(.*?)</code>", lambda m: "`" + re.sub(r"<[^>]+>", "", m.group(1)) + "`", s)
    s = re.sub(r"(?is)<img[^>]*alt=[\"']([^\"']*)[\"'][^>]*>", r"[image: \1]", s)
    s = re.sub(r"(?is)<(li|p|br|h[1-6]|tr|div)[^>]*>", "\n", s)
    s = re.sub(r"<[^>]+>", "", s)
    s = html.unescape(s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    s = re.sub(r"[ \t]{2,}", " ", s)
    return s.strip()


def truncate(s, n):
    s = s or ""
    return s if len(s) <= n else s[:n] + f"\n...[truncated, {len(s)-n} more chars]"


if MODE == 'scan':
    qs = []
    cols = ['Id', 'PostTypeId', 'AcceptedAnswerId', 'AnswerCount', 'Score', 'ViewCount', 'CreationDate', 'Tags', 'Title', 'Body']
    for y in (2024, 2025):
        df = pd.read_parquet(os.path.join(BASE, f'{y}.parquet'), columns=cols)
        q = df[(df['PostTypeId'] == 1) & (df['AcceptedAnswerId'].isna()) &
               (df['AnswerCount'] >= 3) & (df['Score'] >= 2) & (df['ViewCount'] >= 200) &
               (df['Body'].str.len() < 6000)]
        qs.append(q)
        print(f'{y}: candidates {len(q)}', flush=True)
    qs = pd.concat(qs)
    qids = set(qs['Id'])
    # 找这些题的答案，要求≥3个答案票数≥1
    ans_all = []
    for y in (2024, 2025):
        df = pd.read_parquet(os.path.join(BASE, f'{y}.parquet'),
                             columns=['Id', 'PostTypeId', 'ParentId', 'Score', 'CreationDate', 'Body'])
        a = df[(df['PostTypeId'] == 2) & (df['ParentId'].isin(qids)) & (df['Score'] >= 1)]
        ans_all.append(a)
    ans = pd.concat(ans_all)
    print(f'answers with score>=1: {len(ans)}', flush=True)
    g = ans.groupby('ParentId')
    keep = []
    for qid, gg in g:
        if len(gg) < 3:
            continue
        top3 = gg.nlargest(3, 'Score')
        if top3['Score'].min() >= 1 and top3['Score'].iloc[0] > top3['Score'].iloc[2]:
            keep.append((qid, top3))
    # 按答案最低票数排序（越 popular 越好）
    keep.sort(key=lambda kv: (kv[1]['Score'].min(), kv[1]['Score'].sum()), reverse=True)
    print(f'kept questions: {len(keep)}')
    for qid, top3 in keep[:12]:
        qrow = qs[qs['Id'] == qid].iloc[0]
        print('=' * 100)
        print(f"Q{qid} | {qrow['Tags']} | score={qrow['Score']} views={int(qrow['ViewCount'])} {str(qrow['CreationDate'])[:10]}")
        print('Title:', qrow['Title'])
        qt = re.sub(r'\s+', ' ', html_to_text(qrow['Body']))
        print('Q:', qt[:200])
        for _, ar in top3.iterrows():
            at = re.sub(r'\s+', ' ', html_to_text(ar['Body']))
            print(f"  [ans {ar['Id']} score={ar['Score']} {str(ar['CreationDate'])[:10]} len={len(ar['Body'])}] {at[:220]}")
elif MODE == 'build':
    want = [int(x) for x in sys.argv[2].split(',')]
    out = sys.argv[3]
    qs = []
    cols = ['Id', 'PostTypeId', 'AcceptedAnswerId', 'AnswerCount', 'Score', 'ViewCount', 'CreationDate', 'Tags', 'Title', 'Body']
    for y in (2024, 2025, 2026):
        df = pd.read_parquet(os.path.join(BASE, f'{y}.parquet'), columns=cols)
        qs.append(df[df['Id'].isin(want)])
    qs = pd.concat(qs).set_index('Id')
    ids_need = list(want)
    ans = []
    for y in (2024, 2025, 2026):
        df = pd.read_parquet(os.path.join(BASE, f'{y}.parquet'),
                             columns=['Id', 'PostTypeId', 'ParentId', 'Score', 'CreationDate', 'Body'])
        ans.append(df[(df['PostTypeId'] == 2) & (df['ParentId'].isin(ids_need))])
    ans = pd.concat(ans)
    import random, itertools
    def letter_iter():
        for ch in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
            yield ch
    rows = []
    meta = []
    for qid in want:
        qrow = qs.loc[qid]
        gg = ans[ans['ParentId'] == qid].nlargest(3, 'Score')
        order = list(gg['Id'])
        random.Random((int(qid) * 2654435761) & 0xFFFFFFFF).shuffle(order)
        cand_map = {L: int(a) for L, a in zip(letter_iter(), order)}
        blocks = []
        for L, aid in cand_map.items():
            ar = ans[ans['Id'] == aid].iloc[0]
            txt = truncate(html_to_text(ar['Body']), PER_CAND_CHARS)
            blocks.append(f"[Candidate {L}]\n{txt}")
        body_txt = truncate(html_to_text(qrow['Body']), Q_BODY_CHARS)
        user = (f"Title: {qrow['Title']}\nTags: {qrow['Tags']}\nQuestion body:\n{body_txt}\n\n"
                "Candidates (anonymized; votes, time, order and length carry no meaning and must be ignored):\n"
                + "\n\n".join(blocks))
        rows.append({"QuestionId": int(qid), "user": user, "cand_map": cand_map, "accepted": None, "gold_letter": None})
        m = {"QuestionId": int(qid), "cand_map": cand_map, "q_score": int(qrow['Score']), "q_views": int(qrow['ViewCount']),
             "q_date": str(qrow['CreationDate'])[:10], "tags": qrow['Tags'], "title": qrow['Title'],
             "answers": {str(L): {"aid": int(a), "score": int(ans[ans['Id'] == a].iloc[0]['Score']),
                                  "date": str(ans[ans['Id'] == a].iloc[0]['CreationDate'])} for L, a in cand_map.items()}}
        meta.append(m)
    with open(out, 'w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    with open(out.replace('.jsonl', '_meta.json'), 'w', encoding='utf-8') as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    print('wrote', out, 'and meta; qids:', want)
