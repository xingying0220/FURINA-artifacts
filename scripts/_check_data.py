import json, os
base = '/root/autodl-tmp'
out = []

# A2_v2 training data
d2 = f'{base}/sft_data_t3_retrieval_v2'
for f in ['A2_train.jsonl', 'A2_val.jsonl', 'A4_train.jsonl', 'A4_val.jsonl']:
    p = f'{d2}/{f}'
    if os.path.exists(p):
        n = sum(1 for _ in open(p, encoding='utf-8'))
        out.append(f'{f}: {n} lines')

# Check one A2 sample: does it have retrieval cases injected?
p = f'{d2}/A2_train.jsonl'
if os.path.exists(p):
    with open(p, encoding='utf-8') as f:
        line = f.readline()
    ex = json.loads(line)
    msgs = ex['messages']
    sys_msg = msgs[0]['content']
    user_msg = msgs[1]['content'] if len(msgs) > 1 else ''
    out.append(f'A2 QID: {ex.get("QuestionId")}')
    out.append(f'A2 sys len: {len(sys_msg)}')
    out.append(f'A2 user len: {len(user_msg)}')
    out.append(f'A2 has "Retrieved Cases": {"Retrieved" in user_msg or "retrieved" in user_msg}')
    out.append(f'A2 completion: {msgs[-1]["content"][:200]}')

# Check A4 training data system prompt - does it have vote strategy?
p4 = f'{d2}/A4_train.jsonl'
if os.path.exists(p4):
    with open(p4, encoding='utf-8') as f:
        line = f.readline()
    ex = json.loads(line)
    sys_msg = ex['messages'][0]['content']
    out.append(f'A4 sys has "vote_margin": {"vote_margin" in sys_msg}')
    out.append(f'A4 sys has "SINGLE-PASS": {"SINGLE-PASS" in sys_msg}')

# Check adapters
out.append('--- adapters ---')
import subprocess
r = subprocess.run(['ls', '-la', f'{base}/adapters/'], capture_output=True, text=True)
for line in r.stdout.split('\n'):
    if 'A2' in line or 'A4' in line:
        out.append(line)

print('\n'.join(out))
