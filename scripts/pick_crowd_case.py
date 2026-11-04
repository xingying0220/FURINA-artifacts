#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""打印候选案例的故事细节，选出最好讲的"""
import json, os, re
import pandas as pd

TEMP = os.environ.get('TEMP', r'C:\Users\Y9000P\AppData\Local\Temp')
PAYLOADS = os.path.join(TEMP, 'val_payloads.jsonl')
TRAJ = os.path.join(TEMP, 'teacher_val_trajectories.jsonl')
BASE = r'd:\SO\stackoverflow_agree_disagree_2years'

WANT = [79776773, 79690550, 79266971, 79090220, 79436438]

payloads, trajs = {}, {}
for line in open(PAYLOADS, encoding='utf-8'):
    r = json.loads(line)
    if int(r['QuestionId']) in WANT:
        payloads[int(r['QuestionId'])] = r
for line in open(TRAJ, encoding='utf-8'):
    r = json.loads(line)
    qid = int(r.get('QuestionId', 0))
    if qid in WANT and r.get('status') == 'ok':
        trajs[qid] = r.get('trajectory') or {}

ids_need = set()
for p in payloads.values():
    ids_need.update(int(a) for a in p['cand_map'].values())
frames = []
for y in (2024, 2025, 2026):
    df = pd.read_parquet(os.path.join(BASE, f'{y}.parquet'), columns=['Id', 'Score', 'CreationDate', 'Body'])
    frames.append(df[df['Id'].isin(ids_need)])
posts = pd.concat(frames).set_index('Id')
posts = posts[~posts.index.duplicated()]

for qid in WANT:
    if qid not in payloads:
        continue
    p = payloads[qid]
    t = trajs.get(qid) or {}
    u = p['user']
    print('=' * 100)
    print(f'QID {qid}')
    print(u[:260])
    print('--- candidates ---')
    # 切分候选段
    parts = re.split(r'\n\[Candidate ([A-Z])\]\n', u)
    # parts: [前文, 'A', 正文A, 'B', 正文B, ...]
    for i in range(1, len(parts) - 1, 2):
        L = parts[i]
        body = parts[i + 1]
        aid = int(p['cand_map'][L])
        sc = posts.at[aid, 'Score'] if aid in posts.index else '?'
        dt = str(posts.at[aid, 'CreationDate'])[:10] if aid in posts.index else '?'
        txt = body.strip().replace('\n', ' ')
        print(f'[{L}] id={aid} score={sc} date={dt} len={len(body)}')
        print('   ', txt[:400])
    print('--- trajectory ---')
    rk = t.get('ranking') or []
    for r in rk:
        print(f"  p_best={r.get('p_best')} cand={r.get('candidate')} reason={r.get('reason')}")
    print(f"  disputed={t.get('disputed')}")
    print(f"  A2 issues: " + json.dumps({k: v.get('issues') for k, v in (t.get('examinations') or {}).items()}, ensure_ascii=False))
    print(f"  A3: " + json.dumps({k: {'scores': v.get('scores'), 'top': v.get('top_concern')} for k, v in (t.get('critiques') or {}).items()}, ensure_ascii=False))
