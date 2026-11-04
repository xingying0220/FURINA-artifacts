#!/usr/bin/env python
import json, collections

IN = 'student_t1_val_results.jsonl'
rows = []
with open(IN, encoding='utf-8') as f:
    for line in f:
        rows.append(json.loads(line))

print(f'total={len(rows)}')
ok_rows = [r for r in rows if r.get('status')=='ok']
err_rows = [r for r in rows if r.get('status')!='ok']
print(f'ok={len(ok_rows)} errors={len(err_rows)}')

# breakdown of ok by how many stages succeeded
c = collections.Counter()
for r in ok_rows:
    n_ok = sum(1 for k in ['a1_ok','a2_ok','a3_ok','a4_ok'] if r.get(k))
    c[n_ok] += 1
print('\nok_breakdown (stages with valid output):')
for k,v in sorted(c.items()):
    print(f'  {k} stages ok: {v}')

# first failure stage for error rows
ec = collections.Counter()
for r in err_rows:
    failed = [k for k in ['a1_ok','a2_ok','a3_ok','a4_ok'] if not r.get(k)]
    if failed:
        ec[failed[0].replace('_ok','')] += 1
    else:
        ec['other'] += 1
print('\nerrors by first failed stage:')
for k,v in ec.most_common():
    print(f'  {k}: {v}')

# stage-by-stage ok rate
print('\nstage_ok rates:')
for k in ['a1_ok','a2_ok','a3_ok','a4_ok']:
    ok = sum(1 for r in rows if r.get(k))
    print(f'  {k}: {ok}/{len(rows)} = {ok/len(rows):.1%}')
