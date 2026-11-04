import re
p = '/root/autodl-tmp/runs/A2_seed42.log'
data = open(p, 'rb').read().decode('utf-8', 'ignore')
# split on CR or LF
lines = re.split(r'[\r\n]+', data)
steps = []
restarts = 0
for ln in lines:
    m = re.search(r'(\d+)/3453', ln)
    if m:
        steps.append(int(m.group(1)))
    if 'trainable params' in ln:
        restarts += 1
print('file size:', len(data), '| total step-lines:', len(steps), '| trainable-params markers:', restarts)
print('max step:', max(steps) if steps else None)
print('last 12 step values:', steps[-12:])
# show non-tqdm content (errors etc.)
noise = [ln for ln in lines if ln.strip() and '/3453' not in ln and 'it/s' not in ln]
print('\nnon-progress lines (last 15):')
for ln in noise[-15:]:
    print('  ', ln[:160])
