import json
for line in open('/root/autodl-tmp/teacher_trajectories.jsonl'):
    r = json.loads(line)
    if r.get('QuestionId') == 78971666:
        print('candidate_map:', r.get('candidate_map'))
        t = r['trajectory']
        print('examination keys:', list(t['examinations'].keys()))
        print('critique keys:', list(t['critiques'].keys()))
        print('original ranking letters:', [x['candidate'] for x in t['ranking']])
        break
