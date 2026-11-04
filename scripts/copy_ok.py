import json
src = '/root/autodl-tmp/student_t1a3fix_val_results_200.jsonl'
dst = '/root/autodl-tmp/student_t1_a3fix_val_results.jsonl'
n = 0
with open(src) as fi, open(dst, 'w') as fo:
    for line in fi:
        r = json.loads(line)
        if r.get('status') == 'ok':
            fo.write(line)
            n += 1
print('copied', n, 'ok records ->', dst)
