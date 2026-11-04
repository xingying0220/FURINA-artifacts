#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""校验 ablation_config.py 的 prompt 一致性：
1. 被移除模块的报告标签不出现在下游 prompt 中
2. A4 prompt 的 "N reports" 与实际 deps 数量一致
3. 打印每个变体每个 agent 的 Given... 描述供人工核对
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ablation_config import CONFIG, REPORT_LABELS, get_deps

print("=== Ablation config consistency check ===")
all_ok = True

for vname, vcfg in CONFIG.items():
    removed = set(vcfg["removed"])
    if not removed:
        print(f"\n{vname}: no removal (baseline)")
    else:
        print(f"\n{vname}: removed={removed}")

    for agent in vcfg["agents"]:
        prompt = vcfg["sys"][agent]
        deps = get_deps(vname, agent)

        # 检查1: 被移除模块的报告标签不在 prompt 中
        for rm_agent in removed:
            label = REPORT_LABELS.get(rm_agent, "")
            if label and label in prompt:
                print(f"  FAIL: {vname}/{agent} prompt still mentions {label}")
                all_ok = False

        # 检查2: A4 prompt 的 reports 数量
        if agent == "A4":
            if len(deps) == 2 and "three reports" in prompt:
                print(f"  FAIL: {vname}/A4 has 2 deps but prompt says 'three reports'")
                all_ok = False
            elif len(deps) == 3 and "two reports" in prompt:
                print(f"  FAIL: {vname}/A4 has 3 deps but prompt says 'two reports'")
                all_ok = False

        # 提取 Given... 描述
        if "Given" in prompt:
            given_start = prompt.index("Given")
            given_end = prompt.index(":", given_start) + 1 if ":" in prompt[given_start:] else given_start + 120
            given = prompt[given_start:given_end]
        else:
            given = prompt[:120]
        print(f"  {vname}/{agent} deps={deps}: {given}")

print("\n=== Prompt report-block references ===")
for vname, vcfg in CONFIG.items():
    for agent in vcfg["agents"]:
        prompt = vcfg["sys"][agent]
        deps = get_deps(vname, agent)
        # 检查 prompt 中提到的 agent 编号
        mentioned = []
        for a in ["A1", "A2", "A3"]:
            if a in prompt and a in [d for d in deps]:
                mentioned.append(a)
            elif a in prompt and a not in deps:
                if vname != "full":  # full 不检查（所有都在）
                    mentioned.append(f"{a}!NOT_IN_DEPS")
        if mentioned:
            print(f"  {vname}/{agent}: mentions={mentioned} deps={deps}")

print()
if all_ok:
    print("ALL CHECKS PASSED")
else:
    print("SOME CHECKS FAILED - review above")
