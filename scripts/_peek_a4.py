import re
d = open('/root/autodl-tmp/eval_combo_dev.log', 'rb').read().decode(errors='ignore')
d = d.replace('\r', '\n')
ls = [l for l in d.split('\n') if '1858' in l and ('s/it' in l or 'it/s' in l)]
print(ls[-1] if ls else 'none')
