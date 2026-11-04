import re, os
base = '/root/autodl-tmp'
out = []
for name in ['train_A2_v2.log', 'train_A4_v2.log']:
    p = f'{base}/{name}'
    if not os.path.exists(p):
        out.append(f'{name}: not found')
        continue
    d = open(p, encoding='utf-8', errors='ignore').read()
    # first line config
    first = d.split('\n')[0]
    out.append(f'=== {name} ===')
    out.append(f'config: {first[:300]}')
    # epochs
    m = re.search(r'epochs=(\d+)', d)
    out.append(f'epochs: {m.group(1) if m else "?"}')
    # train samples
    m = re.search(r'train=(\d+)', d)
    out.append(f'train samples: {m.group(1) if m else "?"}')
    # final train_loss
    losses = re.findall(r"'train_loss': ([\d.]+)", d)
    out.append(f'final train_loss: {losses[-1] if losses else "?"}')
    # total steps
    m = re.search(r"(\d+)/(\d+) \[", d.split('\n')[-1] if d.split('\n')[-1] else '')
    # try to find max steps
    steps = re.findall(r'\{.*?"train_loss".*?\}', d)
    if steps:
        out.append(f'num logged steps: {len(steps)}')
    out.append('')
print('\n'.join(out))
