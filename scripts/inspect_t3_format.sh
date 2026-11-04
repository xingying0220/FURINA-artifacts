#!/bin/bash
echo '=== prepare_sft_data_t3.py full ==='
cat /root/autodl-tmp/scripts/prepare_sft_data_t3.py
echo ''
echo '=== val_payloads first record keys & user preview ==='
/root/autodl-tmp/envs/soup/bin/python -c "
import json
r = json.loads(open('/root/autodl-tmp/val_payloads.jsonl').readline())
print('keys:', list(r.keys()))
print('QuestionId:', r.get('QuestionId'))
print('gold_letter:', r.get('gold_letter'))
u = r.get('user','')
print('user_len:', len(u))
print('user_head:', u[:500])
"
echo ''
echo '=== T3 A2 train user message (to see how A1 output is embedded) ==='
/root/autodl-tmp/envs/soup/bin/python -c "
import json
r = json.loads(open('/root/autodl-tmp/sft_data_t3/A2_train.jsonl').readline())
msgs = r['messages']
print('system head:', msgs[0]['content'][:200])
print('---user head---')
print(msgs[1]['content'][:800])
print('---user tail---')
print(msgs[1]['content'][-400:])
"
