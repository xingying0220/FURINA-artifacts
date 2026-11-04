import json
rows = [json.loads(l) for l in open('/root/autodl-tmp/teacher_val_trajectories.jsonl')]
n = len(rows)
acc = sum(bool(r['gold_agreement']) for r in rows) / n
disp = sum(bool((r.get('trajectory') or {}).get('disputed')) for r in rows) / n
print(f'teacher val: n={n} acc={acc:.4f} disputed_rate={disp:.4f}')
