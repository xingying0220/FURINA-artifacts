import json
recs = [json.loads(l) for l in open('/root/autodl-tmp/m1_baseline_results.jsonl')]
n = len(recs)
nulls = sum(1 for r in recs if r['m1_top_letter'] is None)
trunc = sum(1 for r in recs if r['finish_reason'] == 'length')
correct = sum(1 for r in recs if r['correct'])
print(f'n={n} correct={correct} acc={correct/n:.4f}')
print(f'parse_fail(null)={nulls} truncated={trunc}')
