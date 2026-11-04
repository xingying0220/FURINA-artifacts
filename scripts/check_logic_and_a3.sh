#!/bin/bash
cd /root/autodl-tmp
echo '=== syntax check eval_student_pipeline_hf.py ==='
/root/autodl-tmp/envs/soup/bin/python -m py_compile scripts/eval_student_pipeline_hf.py && echo "HF eval: syntax OK"
echo ''
echo '=== logic consistency: eval A2 prompt vs training A2 user ==='
/root/autodl-tmp/envs/soup/bin/python -c "
import json
def compact(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(',',':'))
# load one A1 train record to get profile
a1 = json.loads(open('sft_data_t3/A1_train.jsonl').readline())
qid1 = a1['QuestionId']
a1_profile_text = a1['messages'][2]['content']  # assistant output = compact({'profile': ...})
a1_profile = json.loads(a1_profile_text)['profile']
# load the SAME qid from A2 train
a2_user_train = None
for line in open('sft_data_t3/A2_train.jsonl'):
    r = json.loads(line)
    if r['QuestionId'] == qid1:
        a2_user_train = r['messages'][1]['content']
        break
# reconstruct A2 user using eval logic
a1_user = a1['messages'][1]['content']
a2_user_recon = a1_user + '\n\n[A1 Profile Report]\n' + compact({'profile': a1_profile})
print('qid:', qid1)
print('match:', a2_user_train == a2_user_recon)
if a2_user_train != a2_user_recon:
    print('--- train tail ---')
    print(repr(a2_user_train[-300:]))
    print('--- recon tail ---')
    print(repr(a2_user_recon[-300:]))
"
echo ''
echo '=== A3 current progress ==='
tail -3 /root/autodl-tmp/runs/A3_seed42.log 2>/dev/null
