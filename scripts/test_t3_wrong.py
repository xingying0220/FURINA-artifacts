import sys, json
sys.path.insert(0, '/root/autodl-tmp/scripts')
from openai import OpenAI
from correct_t3_trajectories import gen_one, load_key

wrong = []
with open('/root/autodl-tmp/teacher_trajectories.jsonl') as f:
    for line in f:
        r = json.loads(line)
        if r.get('status') == 'ok' and r.get('gold_agreement') is False:
            wrong.append(r)
        if len(wrong) >= 4:
            break
print('picked wrong qids:', [r['QuestionId'] for r in wrong], 'gold:', [r['gold_letter'] for r in wrong])

client = OpenAI(api_key=load_key(), base_url='https://api.deepseek.com')
for r in wrong:
    out, how = gen_one(client, r)
    rk = out['trajectory']['ranking']
    print(f"\nqid={r['QuestionId']} how={how} disputed={out['trajectory']['disputed']}")
    for e in rk:
        print('  ', e['candidate'], e['p_best'], e.get('reason'))
