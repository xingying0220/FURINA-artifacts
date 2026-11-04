import glob, re, os

BASE = '/root/autodl-tmp'
# 找引用 no_answer_results 的脚本
for f in glob.glob(f'{BASE}/scripts/*.py') + glob.glob(f'{BASE}/*.py'):
    try:
        t = open(f, encoding='utf-8', errors='ignore').read()
    except:
        continue
    if 'no_answer_results' in t:
        print(f'=== {os.path.basename(f)} ===')
        # 打印包含该关键词的行及其上下文
        lines = t.split('\n')
        for i, ln in enumerate(lines):
            if 'no_answer_results' in ln:
                s, e = max(0, i-2), min(len(lines), i+3)
                for j in range(s, e):
                    print(f'{j+1}: {lines[j][:120]}')
                print('---')
