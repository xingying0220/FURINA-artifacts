#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""本地关联：val payloads + 教师轨迹 + SO原始parquet票数
找：金标=采纳答案、采纳票数非最高、教师高置信选对(disputed=false, margin>=0.25)"""
import json, os
import pandas as pd

TEMP = os.environ.get('TEMP', r'C:\Users\Y9000P\AppData\Local\Temp')
PAYLOADS = os.path.join(TEMP, 'val_payloads.jsonl')
TRAJ = os.path.join(TEMP, 'teacher_val_trajectories.jsonl')
BASE = r'd:\SO\stackoverflow_agree_disagree_2years'
OUT = os.path.join(BASE, 'scripts', 'best_crowd_case.json')

payloads = {}
for line in open(PAYLOADS, encoding='utf-8'):
    r = json.loads(line)
    payloads[int(r['QuestionId'])] = r

trajs = {}
for line in open(TRAJ, encoding='utf-8'):
    r = json.loads(line)
    if r.get('status') == 'ok':
        trajs[int(r['QuestionId'])] = r.get('trajectory') or {}

print(f'payloads={len(payloads)} trajs={len(trajs)}')

aid2qid = {}
for qid, p in payloads.items():
    for L, aid in (p.get('cand_map') or {}).items():
        aid2qid[int(aid)] = (qid, L)
all_ids = set(aid2qid.keys()) | set(payloads.keys())
print('ids to fetch:', len(all_ids))

frames = []
for y in (2024, 2025, 2026):
    df = pd.read_parquet(os.path.join(BASE, f'{y}.parquet'),
                         columns=['Id', 'PostTypeId', 'CreationDate', 'Score', 'ViewCount'])
    df = df[df['Id'].isin(all_ids)]
    frames.append(df)
    print(f'{y}: matched {len(df)}')
posts = pd.concat(frames).set_index('Id')
posts = posts[~posts.index.duplicated()]
answers = posts[posts['PostTypeId'] == 2]
questions = posts[posts['PostTypeId'] == 1]
print(f'answers={len(answers)} questions={len(questions)}')

rows = []
for qid, p in payloads.items():
    t = trajs.get(qid)
    if not t:
        continue
    ranking = t.get('ranking') or []
    if len(ranking) < 2:
        continue
    gold = p.get('gold_letter')
    cm = {L: int(a) for L, a in (p.get('cand_map') or {}).items()}
    try:
        acc = int(p.get('accepted'))
    except (TypeError, ValueError):
        continue
    acc_letter = next((L for L, a in cm.items() if a == acc), None)
    if acc_letter is None or acc_letter != gold:
        continue
    sc = {}
    dates = {}
    ok = True
    for L, a in cm.items():
        if a not in answers.index:
            ok = False
            break
        sc[L] = int(answers.at[a, 'Score'])
        dates[L] = str(answers.at[a, 'CreationDate'])[:10]
    if not ok or len(sc) < 2:
        continue
    others = {L: s for L, s in sc.items() if L != gold}
    tvl = max(others, key=lambda L: others[L])
    if others[tvl] <= sc[gold]:
        continue
    top = ranking[0].get('candidate')
    p1 = ranking[0].get('p_best') or 0
    p2 = ranking[1].get('p_best') or 0
    if top != gold or t.get('disputed'):
        continue
    margin = p1 - p2
    if margin < 0.25 or p1 < 0.6:
        continue
    qrow = questions.loc[qid] if qid in questions.index else None
    rows.append({
        'qid': qid, 'gold': gold, 'scores': sc, 'dates': dates,
        'top_vote_letter': tvl, 'vote_gap': others[tvl] - sc[gold],
        'p1': round(p1, 3), 'p2': round(p2, 3), 'margin': round(margin, 3),
        'n_cands': len(cm),
        'q_title': '',
        'q_date': (str(qrow['CreationDate'])[:10] if qrow is not None else ''),
        'q_score': (int(qrow['Score']) if qrow is not None else None),
        'q_views': (int(qrow['ViewCount']) if qrow is not None and pd.notna(qrow['ViewCount']) else None),
    })

rows.sort(key=lambda r: (r['vote_gap'], r['margin']), reverse=True)
print(f'\n=== qualified: {len(rows)} ===')
for r in rows[:10]:
    print(json.dumps(r, ensure_ascii=False))

if rows:
    best = rows[0]
    qid = best['qid']
    p = payloads[qid]
    # 候选答案正文（供图使用）
    cand_bodies = {}
    for L, a in {L2: int(a2) for L2, a2 in p['cand_map'].items()}.items():
        if a in answers.index:
            cand_bodies[L] = {'answer_id': a, 'body': str(posts.at[a, 'Body']) if 'Body' in posts.columns else ''}
    # Body 列未读，补读一次
    if not cand_bodies or not cand_bodies.get(best['gold'], {}).get('body'):
        ids_need = [int(a) for a in p['cand_map'].values()]
        bframes = []
        for y in (2024, 2025, 2026):
            df = pd.read_parquet(os.path.join(BASE, f'{y}.parquet'), columns=['Id', 'Body'])
            df = df[df['Id'].isin(ids_need)]
            bframes.append(df)
        bdf = pd.concat(bframes).set_index('Id')
        bdf = bdf[~bdf.index.duplicated()]
        cand_bodies = {L: {'answer_id': a, 'body': str(bdf.at[int(a), 'Body'])} for L, a in p['cand_map'].items()}
    dump = {
        'meta': best,
        'user_text': p['user'],
        'cand_map': p['cand_map'],
        'accepted': p.get('accepted'),
        'trajectory': trajs[qid],
        'cand_bodies': cand_bodies,
    }
    with open(OUT, 'w', encoding='utf-8') as f:
        json.dump(dump, f, ensure_ascii=False, indent=1)
    print(f'\nsaved -> {OUT}')
