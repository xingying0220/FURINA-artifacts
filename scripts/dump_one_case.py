#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""导出 qid=79776773 完整案例数据供画图"""
import json, os
import pandas as pd

TEMP = os.environ.get('TEMP', r'C:\Users\Y9000P\AppData\Local\Temp')
PAYLOADS = os.path.join(TEMP, 'val_payloads.jsonl')
TRAJ = os.path.join(TEMP, 'teacher_val_trajectories.jsonl')
BASE = r'd:\SO\stackoverflow_agree_disagree_2years'
QID = 79776773

p = t = None
for line in open(PAYLOADS, encoding='utf-8'):
    r = json.loads(line)
    if int(r['QuestionId']) == QID:
        p = r
        break
for line in open(TRAJ, encoding='utf-8'):
    r = json.loads(line)
    if int(r.get('QuestionId', 0)) == QID:
        t = r
        break

ids_need = [int(a) for a in p['cand_map'].values()] + [QID]
frames = []
for y in (2024, 2025, 2026):
    df = pd.read_parquet(os.path.join(BASE, f'{y}.parquet'),
                         columns=['Id', 'PostTypeId', 'Score', 'CreationDate', 'ViewCount', 'Body'])
    frames.append(df[df['Id'].isin(ids_need)])
posts = pd.concat(frames).set_index('Id')
posts = posts[~posts.index.duplicated()]

out = {
    'qid': QID,
    'user_text': p['user'],
    'gold': p['gold_letter'],
    'accepted': p['accepted'],
    'cand_map': p['cand_map'],
    'trajectory': t.get('trajectory'),
    'q_meta': {k: (str(posts.at[QID, k]) if QID in posts.index else None)
               for k in ['Score', 'CreationDate', 'ViewCount']},
    'cands': {},
}
for L, aid in p['cand_map'].items():
    aid = int(aid)
    out['cands'][L] = {
        'answer_id': aid,
        'score': int(posts.at[aid, 'Score']),
        'creation': str(posts.at[aid, 'CreationDate']),
        'body': str(posts.at[aid, 'Body']),
    }

dst = os.path.join(BASE, 'scripts', 'case_79776773.json')
with open(dst, 'w', encoding='utf-8') as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
print('saved ->', dst)
print('q_meta:', out['q_meta'])
for L, c in out['cands'].items():
    print(f"[{L}] id={c['answer_id']} score={c['score']} date={c['creation'][:10]} body_len={len(c['body'])}")
