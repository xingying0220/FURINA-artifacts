import json
n = 0
for line in open('/root/autodl-tmp/teacher_trajectories_t3.jsonl'):
    r = json.loads(line)
    if r.get('status') == 't3_error':
        print(r.get('error'))
        n += 1
        if n >= 5:
            break
