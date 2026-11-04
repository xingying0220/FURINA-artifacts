import glob, os, re

BASE = '/root/autodl-tmp'
# 1. 哪些脚本提到 zero_flow / no_accepted / judge_model
print('=== SCRIPTS mentioning zero_flow / no_accepted ===')
for f in glob.glob(f'{BASE}/scripts/*.py') + glob.glob(f'{BASE}/*.py'):
    try:
        t = open(f, encoding='utf-8', errors='ignore').read()
    except Exception:
        continue
    if 'zero_flow' in t or 'no_accepted' in t:
        print(os.path.basename(f))

# 2. 主脚本的参数和输出逻辑（找 pass 统计）
p = f'{BASE}/scripts/run_zero_flow_v3.py'
if os.path.exists(p):
    t = open(p, encoding='utf-8', errors='ignore').read()
    print('\n=== run_zero_flow_v3.py: pass/gate/summary 相关行 ===')
    for i, ln in enumerate(t.split('\n')):
        if re.search(r'pass|gate|summary|acc|rate|progress', ln, re.I) and not ln.strip().startswith('#'):
            print(f'{i+1}: {ln.strip()[:130]}')
