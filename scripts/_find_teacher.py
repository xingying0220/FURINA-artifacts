import os, re, json, glob
base = '/root/autodl-tmp'
out = []

# 找教师相关的结果/日志
for pattern in ['teacher*', '*gpt4*', '*gpt-4*', '*oracle*']:
    for f in glob.glob(f'{base}/{pattern}'):
        out.append(f'found: {f}')

# 搜索所有日志里的准确率
for log in glob.glob(f'{base}/*.log'):
    try:
        d = open(log, encoding='utf-8', errors='ignore').read()
        accs = re.findall(r'top1_acc=([\d.]+)', d)
        for a in accs:
            if float(a) > 0.6:
                out.append(f'{os.path.basename(log)}: top1_acc={a}')
    except:
        pass

# 检查教师轨迹文件
traj_files = glob.glob(f'{base}/teacher*.jsonl')
for f in traj_files:
    n = sum(1 for _ in open(f, encoding='utf-8'))
    out.append(f'traj: {os.path.basename(f)}: {n} lines')

# 看看有没有教师评测结果
for f in glob.glob(f'{base}/*teacher*results*') + glob.glob(f'{base}/*gpt*results*'):
    out.append(f'teacher result: {f}')

print('\n'.join(out[:50]))
