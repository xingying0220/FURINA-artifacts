#!/bin/bash
cd /root/autodl-tmp
echo '=== syntax check both eval scripts ==='
/root/autodl-tmp/envs/soup/bin/python -m py_compile scripts/eval_student_pipeline.py && echo "vLLM eval: syntax OK"
/root/autodl-tmp/envs/soup/bin/python -m py_compile scripts/eval_student_pipeline_hf.py && echo "HF eval: syntax OK"
echo ''
echo '=== full logic consistency: A2/A3/A4 user messages ==='
/root/autodl-tmp/envs/soup/bin/python -c "
import json
def compact(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(',',':'))

# load first A1 train record
a1 = json.loads(open('sft_data_t3/A1_train.jsonl').readline())
qid = a1['QuestionId']
a1_user = a1['messages'][1]['content']
a1_output = json.loads(a1['messages'][2]['content'])  # {'profile': ...}
prof = a1_output['profile']

# find same qid in A2, A3, A4
def find_qid(path, qid):
    for line in open(path):
        r = json.loads(line)
        if r['QuestionId'] == qid:
            return r
    return None

a2 = find_qid('sft_data_t3/A2_train.jsonl', qid)
a3 = find_qid('sft_data_t3/A3_train.jsonl', qid)
a4 = find_qid('sft_data_t3/A4_train.jsonl', qid)

a2_output = json.loads(a2['messages'][2]['content'])  # {'examinations': ...}
exam = a2_output['examinations']
a3_output = json.loads(a3['messages'][2]['content'])  # {'critiques': ...}
crit = a3_output['critiques']

# reconstruct using eval logic
a2_recon = a1_user + '\n\n[A1 Profile Report]\n' + compact(prof)
a3_recon = a1_user + '\n\n[A1 Profile Report]\n' + compact(prof) + '\n\n[A2 Examination Report]\n' + compact(exam)
a4_recon = a1_user + '\n\n[A1 Profile Report]\n' + compact(prof) + '\n\n[A2 Examination Report]\n' + compact(exam) + '\n\n[A3 Critique Report]\n' + compact(crit)

print('qid:', qid)
print('A2 user match:', a2['messages'][1]['content'] == a2_recon)
print('A3 user match:', a3['messages'][1]['content'] == a3_recon)
print('A4 user match:', a4['messages'][1]['content'] == a4_recon)
"
