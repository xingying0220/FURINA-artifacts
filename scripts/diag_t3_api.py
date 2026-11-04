import sys, json
sys.path.insert(0, '/root/autodl-tmp/scripts')
from openai import OpenAI
import correct_t3_trajectories as M

client = OpenAI(api_key=M.load_key(), base_url=M.BASE_URL)

wrong = []
with open(M.TRAJ) as f:
    for line in f:
        r = json.loads(line)
        if r.get('status') == 'ok' and r.get('gold_agreement') is False:
            wrong.append(r)
        if len(wrong) >= 3:
            break

for rec in wrong:
    t = rec['trajectory']
    user_msg = (
        "[A1 Profile Report] " + json.dumps(t["profile"], ensure_ascii=False, separators=(",", ":"))
        + "\n[A2 Examination Report] " + json.dumps(t["examinations"], ensure_ascii=False, separators=(",", ":"))
        + "\n[A3 Critique Report] " + json.dumps(t["critiques"], ensure_ascii=False, separators=(",", ":"))
        + M.CORRECT_DIRECTIVE.format(gold=rec["gold_letter"])
    )
    resp = client.chat.completions.create(
        model=M.MODEL,
        messages=[{"role": "system", "content": M.A4_SYS}, {"role": "user", "content": user_msg}],
        temperature=0, max_tokens=M.MAX_TOKENS, extra_body=M.NO_THINK)
    raw = resp.choices[0].message.content
    print('=' * 60)
    print('qid', rec['QuestionId'], 'gold', rec['gold_letter'], 'letters', list(rec['candidate_map'].keys()))
    print('RAW:', raw[:700])
