import json
for p in ['/root/autodl-tmp/val_payloads.jsonl', '/root/autodl-tmp/teacher_payloads.jsonl']:
    with open(p) as f:
        d = json.loads(f.readline())
    print(p, '-> keys:', list(d.keys()))
    if 'candidate_map' in d:
        print('   cand_map:', d['candidate_map'], 'accepted:', d.get('accepted_answer_id'), 'gold:', d.get('gold_letter'))
