#!/bin/bash
cd /root/autodl-tmp
echo '=== user text of qid=79202947 (see if candidate scores embedded) ==='
/root/autodl-tmp/envs/soup/bin/python -c "
import json
for line in open('val_payloads.jsonl', encoding='utf-8'):
    r = json.loads(line)
    if r['QuestionId'] == 79202947:
        u = r['user']
        print('LEN:', len(u))
        print(u[:3500])
        break
"
echo ''
echo '=== build_teacher_payloads.py (data source & fields) ==='
head -80 scripts/build_teacher_payloads.py
echo ''
echo '=== candidate data files ==='
ls -la /root/autodl-tmp/*.parquet /root/autodl-tmp/data/ 2>/dev/null | head -20
