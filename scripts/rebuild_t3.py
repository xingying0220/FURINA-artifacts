import json
# rebuild t3 file: gold-correct originals (keep) + existing api-fixed records
api_rows = {}
with open('/root/autodl-tmp/teacher_trajectories_t3.jsonl') as f:
    for line in f:
        r = json.loads(line)
        if r.get('t3_fix') == 'api':
            api_rows[int(r['QuestionId'])] = line
print('api rows retained:', len(api_rows))

n_keep = 0
with open('/root/autodl-tmp/teacher_trajectories.jsonl') as src, \
     open('/root/autodl-tmp/teacher_trajectories_t3_rebuilt.jsonl', 'w') as out:
    for line in src:
        r = json.loads(line)
        if r.get('status') != 'ok':
            continue
        qid = int(r['QuestionId'])
        if qid in api_rows:
            out.write(api_rows[qid])
        elif r.get('gold_agreement') is True:
            out.write(line)
            n_keep += 1
print('keep rows restored:', n_keep, '| total:', n_keep + len(api_rows))
