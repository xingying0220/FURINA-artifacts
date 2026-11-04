#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""找：无已采纳答案 + 多答案 + 教师高置信选对(gold)的案例，打印故事细节"""
import json, os, re
import pandas as pd

TEMP = os.environ.get('TEMP', r'C:\Users\Y9000P\AppData\Local\Temp')
PAYLOADS = os.path.join(TEMP, 'val_payloads.jsonl')
TRAJ = os.path.join(TEMP, 'teacher_val_trajectories.jsonl')
BASE = r'd:\SO\stackoverflow_agree_disagree_2years'

payloads, trajs = {}, {}
for line in open(PAYLOADS, encoding='utf-8'):
    r = json.loads(line)
    payloads[int(r['QuestionId'])] = r
for line in open(TRAJ, encoding='utf-8'):
    r = json.loads(line)
    if r.get('status') == 'ok':
        trajs[int(r['QuestionId'])] = r.get('trajectory') or {}

aid2qid = {}
for qid, p in payloads.items():
    for L, aid in p['cand_map'].items():
        aid2qid[int(aid)] = qid
ids_need = set(aid2qid) | set(payloads)
frames = []
for y in (2024, 2025, 2026):
    df = pd.read_parquet(os.path.join(BASE, f'{y}.parquet'), columns=['Id', 'PostTypeId', 'Score', 'CreationDate', 'ViewCount'])
    frames.append(df[df['Id'].isin(ids_need)])
posts = pd.concat(frames).set_index('Id')
posts = posts[~posts.index.duplicated()]


def is_no_acc(acc):
    if acc is None:
        return True
    if isinstance(acc, float) and pd.isna(acc):
        return True
    if isinstance(acc, str) and acc.strip().lower() in ('', 'none', 'nan', 'null', '0'):
        return True
    return False


# 先验证：无采纳题的 gold 规则 = 最高票
noacc_total, gold_is_top, gold_not_top = 0, 0, 0
results = []
for qid, p in payloads.items():
    t = trajs.get(qid)
    if not t:
        continue
    ranking = t.get('ranking') or []
    if len(ranking) < 2:
        continue
    if not is_no_acc(p.get('accepted')):
        continue
    gold = p.get('gold_letter')
    cm = {L: int(a) for L, a in p['cand_map'].items()}
    if not gold or len(cm) < 2:
        continue
    sc, ok = {}, True
    for L, a in cm.items():
        if a not in posts.index:
            ok = False
            break
        sc[L] = int(posts.at[a, 'Score'])
    if not ok:
        continue
    noacc_total += 1
    top_vote = max(sc, key=lambda L: sc[L])
    if gold == top_vote:
        gold_is_top += 1
    else:
        gold_not_top += 1
    p1 = ranking[0].get('p_best') or 0
    p2 = ranking[1].get('p_best') or 0
    top = ranking[0].get('candidate')
    if top != gold or t.get('disputed'):
        continue
    margin = p1 - p2
    if margin < 0.25 or p1 < 0.6:
        continue
    qrow = posts.loc[qid] if qid in posts.index else None
    results.append({
        'qid': qid, 'gold': gold, 'scores': sc, 'top_vote': top_vote,
        'p1': round(p1, 2), 'p2': round(p2, 2), 'margin': round(margin, 2),
        'n_cands': len(cm),
        'q_date': str(qrow['CreationDate'])[:10] if qrow is not None else '',
        'q_score': int(qrow['Score']) if qrow is not None else None,
        'q_views': int(qrow['ViewCount']) if qrow is not None and pd.notna(qrow['ViewCount']) else None,
    })

print(f'no-accepted val questions: {noacc_total}, gold==top_vote: {gold_is_top}, gold!=top_vote: {gold_not_top}')
results.sort(key=lambda r: (r['margin'], r['n_cands']), reverse=True)
print(f'qualified: {len(results)}')
for r in results[:8]:
    print(json.dumps(r, ensure_ascii=False))

WANT = [r['qid'] for r in results[:5]]
for qid in WANT:
    p = payloads[qid]
    t = trajs[qid]
    u = p['user']
    print('=' * 100)
    print(f'QID {qid}')
    print(u[:240])
    parts = re.split(r'\n\[Candidate ([A-Z])\]\n', u)
    for i in range(1, len(parts) - 1, 2):
        L = parts[i]
        body = parts[i + 1]
        aid = int(p['cand_map'][L])
        sc = posts.at[aid, 'Score'] if aid in posts.index else '?'
        dt = str(posts.at[aid, 'CreationDate'])[:10] if aid in posts.index else '?'
        txt = re.sub(r'\s+', ' ', body.strip())
        print(f'[{L}] score={sc} date={dt} len={len(body)}')
        print('   ', txt[:320])
    print('--- trajectory ---')
    print(json.dumps(t, ensure_ascii=False, indent=None)[:2600])
