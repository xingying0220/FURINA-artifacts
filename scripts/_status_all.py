import re, os, glob
base = '/root/autodl-tmp'
out = []

# combo A4 progress
try:
    d = open(f'{base}/eval_combo_dev.log','rb').read().decode(errors='ignore').replace('\r','\n')
    ls = [l for l in d.split('\n') if '1858' in l and ('s/it' in l or 'it/s' in l)]
    out.append('COMBO_A4: ' + (ls[-1] if ls else 'none'))
except Exception as e:
    out.append(f'COMBO_A4: err {e}')

# combo process elapsed
try:
    import subprocess
    et = subprocess.check_output(['ps','-o','etime=','-p','109202']).decode().strip()
    out.append('COMBO_ELAPSED: ' + et)
except:
    out.append('COMBO_ELAPSED: process not found (finished?)')

# chain_a2v2_3ep log
try:
    out.append('A2V2_LOG: ' + open(f'{base}/chain_a2v2_3ep.log').read().strip().split('\n')[-1])
except:
    out.append('A2V2_LOG: not found')

# qwen baseline
try:
    files = glob.glob(f'{base}/no_answer_results_qwen/*.json')
    out.append(f'QWEN_COUNT: {len(files)}/1000')
except:
    out.append('QWEN_COUNT: err')

# no_answer deepseek
try:
    files = glob.glob(f'{base}/no_answer_results/*.json')
    out.append(f'DEEPSEEK_COUNT: {len(files)}/1000')
except:
    out.append('DEEPSEEK_COUNT: err')

print('\n'.join(out))
