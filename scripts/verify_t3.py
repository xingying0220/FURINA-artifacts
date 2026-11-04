import json
from collections import Counter
P = '/root/autodl-tmp/teacher_trajectories_t3.jsonl'
how = Counter()
qids = []
bad = 0
for line in open(P):
    r = json.loads(line)
    qid = r.get('QuestionId')
    qids.append(qid)
    if r.get('status') != 'ok':
        how[r.get('status', 'no_status')] += 1
        continue
    how[r.get('t3_fix', 'keep')] += 1
    t = r.get('trajectory') or {}
    rk = t.get('ranking') or []
    if not rk or rk[0].get('candidate') != r.get('gold_letter'):
        bad += 1
print('status breakdown:', dict(how))
print('total lines:', len(qids), '| unique qids:', len(set(qids)))
dups = [q for q, c in Counter(qids).items() if c > 1]
print('duplicate qids:', len(dups))
print('rows where top1 != gold:', bad)
