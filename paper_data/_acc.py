import json, os

os.chdir(r'd:\SO\stackoverflow_agree_disagree_2years\paper_data')
for f in sorted(os.listdir('.')):
    if not (f.startswith('student_') and f.endswith('_val_results.jsonl')):
        continue
    ok = 0; n = 0; perr = 0; miss = 0
    for line in open(f, encoding='utf-8'):
        d = json.loads(line)
        if d.get('error'):
            perr += 1; continue
        g = d.get('gold_letter') or d.get('gold')
        p = d.get('student_top_letter') or d.get('predicted')
        if not g or not p:
            miss += 1; continue
        n += 1
        if str(g).upper() == str(p).upper():
            ok += 1
    if n > 0:
        print(f'{f}: acc={ok/n:.4f} n={n} parse_err={perr} missing={miss}')
    else:
        print(f'{f}: NO VALID ITEMS (err={perr} miss={miss})')
