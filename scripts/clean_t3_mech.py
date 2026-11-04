import json
P = '/root/autodl-tmp/teacher_trajectories_t3.jsonl'
keep_lines = []
counts = {'keep': 0, 'api': 0, 'mech': 0, 'other': 0}
with open(P) as f:
    for line in f:
        try:
            r = json.loads(line)
        except Exception:
            counts['other'] += 1
            continue
        how = r.get('t3_fix')
        if how in ('keep', 'api'):
            keep_lines.append(line)
            counts[how] += 1
        elif how == 'mech':
            counts['mech'] += 1
        else:
            counts['other'] += 1
with open(P, 'w') as f:
    f.writelines(keep_lines)
print('removed mech:', counts['mech'], '| retained keep:', counts['keep'], 'api:', counts['api'],
      '| other dropped:', counts['other'])
