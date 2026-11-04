import json
SRC = '/root/autodl-tmp/teacher_trajectories.jsonl'
DST = '/root/autodl-tmp/teacher_trajectories_correct.jsonl'
n_all = n_keep = 0
with open(SRC) as f, open(DST, 'w') as o:
    for line in f:
        r = json.loads(line)
        if r.get('status') != 'ok':
            continue
        n_all += 1
        if r.get('gold_agreement') is True:
            o.write(line)
            n_keep += 1
print(f'ok_total={n_all} correct_kept={n_keep} dropped={n_all - n_keep}')
