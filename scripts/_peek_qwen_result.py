import json, glob, os, re

BASE = '/root/autodl-tmp'

# 1. 看一个 Qwen 结果文件的完整结构（去掉 meta 正文）
f = sorted(glob.glob(f'{BASE}/no_answer_results_qwen/*.json'))[0]
d = json.load(open(f, encoding='utf-8'))
print('=== QWEN RESULT KEYS ===')
print(list(d.keys()))
for k, v in d.items():
    if k == 'meta':
        print('meta keys:', list(v.keys()) if isinstance(v, dict) else type(v))
    else:
        s = json.dumps(v, ensure_ascii=False)
        print(f'{k}: {s[:200]}')

# 2. 看 gold 输入文件结构
print('\n=== EVAL INPUT ===')
with open(f'{BASE}/no_accepted_eval_1000.jsonl', encoding='utf-8') as fh:
    line = fh.readline()
rec = json.loads(line)
print('eval input keys:', list(rec.keys()))
for k, v in rec.items():
    s = json.dumps(v, ensure_ascii=False)
    print(f'{k}: {s[:150]}')
