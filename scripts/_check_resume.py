import re, os

BASE = '/root/autodl-tmp'
p = f'{BASE}/scripts/train_qlora.py'
t = open(p, encoding='utf-8', errors='ignore').read()

# 1. argparse 参数
print('=== argparse args ===')
for m in re.finditer(r'add_argument\(\s*[\'"](--?[\w-]+)[\'"]([^)]*)\)', t):
    print(' ', m.group(1), m.group(2)[:80].replace('\n', ' '))

# 2. adapter 加载相关逻辑
print('\n=== resume/init/load adapter 相关行 ===')
for i, ln in enumerate(t.split('\n')):
    if re.search(r'resume|init.*adapter|load_adapter|PeftModel|from_pretrained.*adapter|pretrained.*lora|init_from', ln, re.I):
        print(f'{i+1}: {ln.strip()[:130]}')

# 3. adapter 目录是否存在（1ep 版本）
ADB = f'{BASE}/adapters'
for d in sorted(os.listdir(ADB)):
    if 'A2' in d:
        sub = os.path.join(ADB, d)
        files = os.listdir(sub) if os.path.isdir(sub) else []
        print(f'{d}: {files[:6]}')
