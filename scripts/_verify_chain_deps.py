import os, json

BASE = '/root/autodl-tmp'
checks = []

def chk(label, path, expect_lines=None):
    if not os.path.exists(path):
        checks.append((label, path, 'MISSING', False))
        return
    if os.path.isdir(path):
        n = len(os.listdir(path))
        checks.append((label, path, f'dir, {n} entries', n > 0))
    else:
        sz = os.path.getsize(path)
        n = None
        if expect_lines is not None:
            with open(path, encoding='utf-8', errors='ignore') as f:
                n = sum(1 for _ in f)
            checks.append((label, path, f'{sz}B, {n} lines', True))
        else:
            checks.append((label, path, f'{sz}B', True))

# master 脚本环节依赖
chk('combo缓存A1', f'{BASE}/stage_cache/combo_A1.jsonl')
chk('combo缓存RET', f'{BASE}/stage_cache/combo_RET.json')
chk('woA4脚本', f'{BASE}/scripts/ablation_wo_a4.py')
chk('eval脚本', f'{BASE}/scripts/eval_student_pipeline.py')

# chain35 依赖
chk('val_payloads(400题抽样源)', f'{BASE}/val_payloads.jsonl', expect_lines=True)
chk('teacher_val_trajectories', f'{BASE}/teacher_val_trajectories.jsonl', expect_lines=True)
chk('A1_t3ret adapter', f'{BASE}/adapters/A1_t3ret_seed42/final')
chk('A3_t3ret adapter', f'{BASE}/adapters/A3_t3ret_seed42/final')

# chain4 依赖
chk('test_payloads', f'{BASE}/test_payloads.jsonl', expect_lines=True)
chk('sft_data_a5/A5_train', f'{BASE}/sft_data_a5/A5_train.jsonl', expect_lines=True)
chk('sft_data_a5/A5_val', f'{BASE}/sft_data_a5/A5_val.jsonl', expect_lines=True)

# chain35/chain4 脚本的 cd 补丁预检（master 步骤7会打）
for name in ['_chain_retrain_check.sh', '_chain_test_a5.sh']:
    p = f'{BASE}/{name}'
    t = open(p, encoding='utf-8').read()
    has_cd = bool([l for l in t.split('\n') if l.strip() == 'cd $BASE'])
    checks.append((f'{name} 已含cd修复', p, f'cd $BASE present: {has_cd}', True))

print(f'{"CHECK":34s} {"STATUS":30s} OK?')
ok_all = True
for label, path, status, ok in checks:
    if not ok:
        ok_all = False
    print(f'{label:34s} {status:30s} {"OK" if ok else "** FAIL **"}')
print('\nALL OK' if ok_all else '\nSOME MISSING — fix needed')
