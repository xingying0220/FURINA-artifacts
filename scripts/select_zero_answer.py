#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""零回答帖演示案例：scan 扫描候选题；build QID 输出零候选 payload + meta"""
import json, os, re, sys, html
import pandas as pd

BASE = r'd:\SO\stackoverflow_agree_disagree_2years'
MODE = sys.argv[1] if len(sys.argv) > 1 else 'scan'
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


def find_row(qid):
    cols = ['Id', 'PostTypeId', 'AcceptedAnswerId', 'AnswerCount', 'Score', 'ViewCount',
            'CreationDate', 'Tags', 'Title', 'Body']
    for y in (2024, 2025):
        df = pd.read_parquet(os.path.join(BASE, f'{y}.parquet'), columns=cols)
        hit = df[(df['PostTypeId'] == 1) & (df['Id'] == qid)]
        if len(hit):
            return hit.iloc[0]
    return None


if MODE == 'scan':
    rows = []
    cols = ['Id', 'PostTypeId', 'AnswerCount', 'Score', 'ViewCount', 'CreationDate', 'Tags', 'Title', 'Body']
    for y in (2024, 2025):
        df = pd.read_parquet(os.path.join(BASE, f'{y}.parquet'), columns=cols)
        q = df[(df['PostTypeId'] == 1) & (df['AnswerCount'] == 0) &
               (df['Score'] >= 3) & (df['ViewCount'] >= 400) &
               (df['Body'].str.len() >= 1000) & (df['Body'].str.len() < 7000) &
               (df['Body'].str.contains('<pre', na=False))]
        for _, r in q.iterrows():
            rows.append((int(r['Id']), int(r['Score']), int(r['ViewCount']),
                         str(r['CreationDate'])[:10], str(r['Tags'])[:55], str(r['Title'])[:95]))
    rows.sort(key=lambda t: -t[2])
    for t in rows[:30]:
        print(t)
    print('total:', len(rows))

elif MODE == 'build':
    qid = int(sys.argv[2])
    r = find_row(qid)
    if r is None:
        raise SystemExit(f'qid {qid} not found')
    body_text = truncate(html_to_text(str(r['Body'])), Q_BODY_CHARS)
    title = str(r['Title'])
    tags = str(r['Tags'])
    user = (
        f"Title: {title}\nTags: {tags}\nQuestion body:\n{body_text}\n\n"
        "Candidates (anonymized; votes, time, order and length carry no meaning and must be ignored):\n"
        "(none — this question currently has zero answers)"
    )
    out = os.path.join(BASE, 'scripts', f'zero_payload_{qid}.jsonl')
    with open(out, 'w', encoding='utf-8') as f:
        f.write(json.dumps({
            "QuestionId": qid,
            "user": user,
            "cand_map": {},
            "accepted": None,
            "gold_letter": None,
            "title": title,
            "tags": tags,
            "body_text": body_text,
            "score": int(r['Score']),
            "views": int(r['ViewCount']),
            "date": str(r['CreationDate'])[:10],
            "answer_count": int(r['AnswerCount']),
        }, ensure_ascii=False) + "\n")
    print('written:', out, '| qid', qid, '| score', int(r['Score']), '| views', int(r['ViewCount']),
          '| body_chars', len(body_text))
