import os, re, json, glob
base = '/root/autodl-tmp'
out = []

# 找所有评测结果文件
for f in glob.glob(f'{base}/student_combo*results*.jsonl') + glob.glob(f'{base}/student_*dev*.jsonl'):
    n = sum(1 for _ in open(f, encoding='utf-8'))
    out.append(f'{os.path.basename(f)}: {n} lines')

# 找所有评测日志里的 top1_acc
for log in glob.glob(f'{base}/eval_combo*.log') + glob.glob(f'{base}/eval_*.log'):
    try:
        d = open(log, encoding='utf-8', errors='ignore').read()
        accs = re.findall(r'top1_acc=([\d.]+)', d)
        if accs:
            out.append(f'{os.path.basename(log)}: top1_acc={accs[-1]}')
    except:
        pass

# ablation 目录
abl = f'{base}/ablation'
if os.path.exists(abl):
    for log in glob.glob(f'{abl}/eval_*.log'):
        try:
            d = open(log, encoding='utf-8', errors='ignore').read()
            accs = re.findall(r'top1_acc=([\d.]+)', d)
            if accs:
                out.append(f'ablation/{os.path.basename(log)}: top1_acc={accs[-1]}')
        except:
            pass

print('\n'.join(out))
