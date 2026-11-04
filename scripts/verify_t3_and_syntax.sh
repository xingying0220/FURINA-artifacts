#!/bin/bash
cd /root/autodl-tmp
echo '=== verify T3 trajectories (top1==gold) ==='
/root/autodl-tmp/envs/soup/bin/python scripts/verify_t3.py
echo ''
echo '=== syntax check eval_student_pipeline.py ==='
/root/autodl-tmp/envs/soup/bin/python -m py_compile scripts/eval_student_pipeline.py && echo "eval_student_pipeline.py: syntax OK"
echo ''
echo '=== syntax check train_qlora.py ==='
/root/autodl-tmp/envs/soup/bin/python -m py_compile scripts/train_qlora.py && echo "train_qlora.py: syntax OK"
echo ''
echo '=== chmod +x run_t3_seed42.sh ==='
chmod +x scripts/run_t3_seed42.sh && echo "run_t3_seed42.sh is executable"
echo ''
echo '=== verify adapter paths resolve for T3 eval (dry check) ==='
/root/autodl-tmp/envs/soup/bin/python -c "
import os
ADAPTER_BASE='/root/autodl-tmp/adapters'
for tag in ['','t3']:
    tp = f'{tag}_' if tag else ''
    ok=True
    for a in ['A1','A2','A3','A4']:
        p=os.path.join(ADAPTER_BASE, f'{a}_{tp}seed42', 'final', 'adapter_model.safetensors')
        exists=os.path.exists(p)
        if not exists: ok=False
        print(f'  tag={tag!r:5} {a}: {\"OK\" if exists else \"MISSING\"} {p}')
    print(f'  -> tag={tag!r} all adapters ready: {ok}')
"
