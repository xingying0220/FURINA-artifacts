import os, re

BASE = '/root/autodl-tmp'
p = f'{BASE}/scripts/_inspect_results.py'
t = open(p, encoding='utf-8', errors='ignore').read()
print(t[:3000])
