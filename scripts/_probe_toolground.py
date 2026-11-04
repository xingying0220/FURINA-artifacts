# -*- coding: utf-8 -*-
"""探测 v2: 无语言标记块 -> 启发式语言识别 + Python ast 真判率"""
import json, re, ast
from collections import Counter

PAY = "/root/autodl-tmp/val_payloads.jsonl"
FENCE = re.compile(r"```[^\n]*\n(.*?)```", re.S)


def detect_lang(code):
    c = code.strip()
    if not c:
        return "empty"
    # 强 Python 信号
    if re.search(r"^\s*(def |class |import |from \S+ import|print\()", c, re.M):
        return "python"
    if re.search(r":\s*$", c, re.M) and not re.search(r"[{};]", c):
        return "python?"
    # JS/TS
    if re.search(r"(const |let |var |=>|function\s*\w*|require\(|import .* from )", c):
        return "js/ts"
    # shell
    if re.search(r"^\s*(\$ |sudo |npm |pip |curl |cd |export )", c, re.M):
        return "shell"
    # C/Java/C# 家族
    if re.search(r"[{};]", c) and re.search(r"(public |private |void |int main|System\.out|#include|std::)", c):
        return "c-family"
    if "{" in c and "}" in c and ";" in c:
        return "brace-like"
    return "unknown"


n_q = 0
py_verifiable_q = 0
lang_cnt = Counter()
py_tot = py_ok = py_fail = 0
samples_unknown = []

for line in open(PAY, encoding="utf-8"):
    r = json.loads(line)
    blocks = [b for b in FENCE.findall(r.get("user", "")) if b.strip()]
    n_q += 1
    q_py_ok = False
    for code in blocks:
        lg = detect_lang(code)
        lang_cnt[lg] += 1
        if lg.startswith("python"):
            py_tot += 1
            try:
                ast.parse(code.strip())
                py_ok += 1
                q_py_ok = True
            except SyntaxError:
                py_fail += 1
                if len(samples_unknown) < 5:
                    samples_unknown.append(code.strip()[:120])
        elif lg == "unknown" and len(samples_unknown) < 5:
            samples_unknown.append(code.strip()[:120])
    if q_py_ok:
        py_verifiable_q += 1

print(f"总题数={n_q}")
print(f"含至少一个'ast 判定通过的 Python 块'的题={py_verifiable_q} ({py_verifiable_q/n_q:.3f})")
print("\n启发式语言分布:")
for k, v in lang_cnt.most_common():
    print(f"  {k:12s} {v}")
print(f"\nPython 块: 总={py_tot}  ast通过={py_ok} ({py_ok/max(py_tot,1):.3f})  失败={py_fail}")
print("\n未识别/失败样例:")
for s in samples_unknown:
    print("---"); print(s.replace("\n", " | ")[:140])
