# -*- coding: utf-8 -*-
import json, re, shutil, subprocess, importlib.util
from collections import Counter

# 1) 候选数量分布 & 分隔符
n_cand = Counter()
markers = Counter()
MRK = re.compile(r"^\[Candidate ([A-Z])\]", re.M)
for line in open("/root/autodl-tmp/val_payloads.jsonl", encoding="utf-8"):
    r = json.loads(line)
    letters = MRK.findall(r["user"])
    n_cand[len(letters)] += 1
    markers[tuple(sorted(set(letters)))] += 1
print("候选数分布:", dict(n_cand))
print("letter 组合 top5:", markers.most_common(5))

# 2) Python 侧工具
for mod in ("pyflakes", "tree_sitter", "esprima"):
    print(f"py module {mod}:", "YES" if importlib.util.find_spec(mod) else "no")

# 3) 系统侧编译器/运行时
for cmd in ("node", "npm", "g++", "gcc", "clang", "java", "tsc", "rustc"):
    p = shutil.which(cmd)
    ver = ""
    if p:
        try:
            out = subprocess.run([cmd, "--version"], capture_output=True, text=True, timeout=10)
            ver = (out.stdout or out.stderr).strip().splitlines()[0][:60]
        except Exception as e:
            ver = f"err {e}"
    print(f"{cmd:8s}: {p or 'not found'}  {ver}")
