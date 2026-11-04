import json
P = '/root/autodl-tmp/teacher_val_trajectories.jsonl'
keep, drop = 0, 0
out = []
with open(P) as f:
    for line in f:
        try:
            r = json.loads(line)
        except Exception:
            drop += 1
            continue
        if r.get('status') == 'ok':
            out.append(line)
            keep += 1
        else:
            drop += 1
with open(P, 'w') as f:
    f.writelines(out)
print(f'kept={keep} removed={drop}')
