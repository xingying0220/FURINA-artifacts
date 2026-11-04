#!/bin/bash
echo '---T3 file counts---'
wc -l /root/autodl-tmp/sft_data_t3/*.jsonl
echo '---T3 A1 first record keys---'
/root/autodl-tmp/envs/soup/bin/python -c "
import json
r = json.loads(open('/root/autodl-tmp/sft_data_t3/A1_train.jsonl').readline())
print('keys:', list(r.keys()))
print('QuestionId:', r.get('QuestionId'))
msgs = r.get('messages', [])
print('n_messages:', len(msgs))
for i,m in enumerate(msgs):
    print(f'  msg[{i}] role={m.get(\"role\")} content_len={len(m.get(\"content\",\"\"))}')
"
echo '---prepare_sft_data_t3.py on server?---'
ls -la /root/autodl-tmp/scripts/prepare_sft_data_t3.py 2>/dev/null && head -60 /root/autodl-tmp/scripts/prepare_sft_data_t3.py
echo '---train script arg list---'
grep -n 'add_argument' /root/autodl-tmp/scripts/train_qlora.py
echo '---val payloads & teacher val---'
ls -la /root/autodl-tmp/val_payloads.jsonl /root/autodl-tmp/teacher_val_trajectories.jsonl 2>/dev/null
wc -l /root/autodl-tmp/val_payloads.jsonl /root/autodl-tmp/teacher_val_trajectories.jsonl 2>/dev/null
