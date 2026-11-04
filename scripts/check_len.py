import json
lens = []
with open('/root/autodl-tmp/val_payloads.jsonl', encoding='utf-8') as f:
    for line in f:
        it = json.loads(line)
        lens.append(len(it['user']))
lens.sort()
n = len(lens)
print(f'user field char len: min={lens[0]} p50={lens[n//2]} p90={lens[int(n*0.9)]} p95={lens[int(n*0.95)]} p99={lens[int(n*0.99)]} max={lens[-1]}')
print(f'est tokens (char/3.5): p95~{lens[int(n*0.95)]/3.5:.0f} p99~{lens[int(n*0.99)]/3.5:.0f} max~{lens[-1]/3.5:.0f}')
