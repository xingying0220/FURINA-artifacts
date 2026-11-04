import json
P = '/root/autodl-tmp/teacher_trajectories_t3.jsonl'
seen = set()
kept = []
dropped_err = dropped_dup = 0
for line in open(P):
    r = json.loads(line)
    if r.get('status') not in ('ok', None) and 'trajectory' not in r:
        dropped_err += 1
        continue
    if r.get('status') == 't3_error':
        dropped_err += 1
        continue
    qid = r.get('QuestionId')
    if qid in seen:
        dropped_dup += 1
        continue
    seen.add(qid)
    kept.append(line)
with open(P, 'w') as f:
    f.writelines(kept)
print(f'dropped errors={dropped_err} duplicates={dropped_dup} | retained={len(kept)}')
