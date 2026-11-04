import os, re, subprocess, json
base = '/root/autodl-tmp'
adb = f'{base}/adapters'

# combo 当前软链接
links = {}
for a in ['A1', 'A2', 'A3', 'A4']:
    p = f'{adb}/{a}_combo_seed42'
    if os.path.islink(p):
        links[a] = os.readlink(p)

# 检查每个 adapter 的训练日志
logs = {
    'A1_t3ret': f'{base}/train_A1_t3ret.log',
    'A2_t3ret': f'{base}/train_A2_t3ret.log',
    'A2_v2': f'{base}/train_A2_v2.log',
    'A2_v2_3ep': f'{base}/train_A2_v2_3ep.log',
    'A3_t3ret': f'{base}/train_A3_t3ret.log',
    'A4_v2': f'{base}/train_A4_v2.log',
    'A4_t3ret': f'{base}/train_A4_t3ret.log',
}

print('=== combo 软链接 ===')
for a, tgt in links.items():
    print(f'{a}_combo -> {tgt}')

print('\n=== 训练日志检查 ===')
for name, logp in logs.items():
    if not os.path.exists(logp):
        print(f'{name}: 日志不存在')
        continue
    d = open(logp, encoding='utf-8', errors='ignore').read()
    m_ep = re.search(r'epochs=(\d+)', d)
    m_loss = re.search(r"'train_loss': '([\d.]+)'", d)
    m_final = re.findall(r"'loss': '([\d.]+)'", d)
    ep = m_ep.group(1) if m_ep else '?'
    loss = m_loss.group(1) if m_loss else '?'
    final = m_final[-1] if m_final else '?'
    print(f'{name}: epochs={ep} train_loss={loss} final_step_loss={final}')

# 当前训练进程
print('\n=== 当前训练进程 ===')
r = subprocess.run(['ps', '-eo', 'pid,etime,cmd'], capture_output=True, text=True)
for line in r.stdout.split('\n'):
    if 'train_qlora' in line and 'grep' not in line:
        print(line)
