#!/usr/bin/env python3
import re, sys

def sum_tokens(logfile):
    total_pt = 0
    total_ct = 0
    max_done = 0
    try:
        with open(logfile) as f:
            for line in f:
                m = re.search(r"pt=(\d+)", line)
                if m: total_pt += int(m.group(1))
                m = re.search(r"ct=(\d+)", line)
                if m: total_ct += int(m.group(1))
                m = re.search(r"done=(\d+)", line)
                if m: max_done = max(max_done, int(m.group(1)))
    except FileNotFoundError:
        return None, None, 0
    return total_pt, total_ct, max_done

print("=== API Cost Summary (deepseek-flash off-peak pricing) ===")
print("Off-peak: input ¥1/M tokens, output ¥4/M tokens")
print()

grand_pt = 0
grand_ct = 0

# 1. Phase 2 regen (with retrieval) - main log
pt, ct, done = sum_tokens("/root/autodl-tmp/logs/regen_retrieval_full.log")
if pt:
    cost = pt/1e6 * 1 + ct/1e6 * 4
    print(f"Phase 2 regen (regen_retrieval_full.log): done={done}")
    print(f"  prompt={pt:,} completion={ct:,} -> ¥{cost:.2f}")
    grand_pt += pt; grand_ct += ct
else:
    print("Phase 2 regen: no data")

# 2. Earlier regen (cron) - initial Phase 2 attempts
pt, ct, done = sum_tokens("/root/autodl-tmp/logs/regen_cron.log")
if pt:
    cost = pt/1e6 * 1 + ct/1e6 * 4
    print(f"Earlier regen (regen_cron.log): done={done}")
    print(f"  prompt={pt:,} completion={ct:,} -> ¥{cost:.2f}")
    grand_pt += pt; grand_ct += ct
else:
    print("Earlier regen (regen_cron.log): no token data")

# 3. 50-sample test regen
pt, ct, done = sum_tokens("/root/autodl-tmp/logs/regen_retrieval_50.log")
if pt:
    cost = pt/1e6 * 1 + ct/1e6 * 4
    print(f"50-sample regen (regen_retrieval_50.log): done={done}")
    print(f"  prompt={pt:,} completion={ct:,} -> ¥{cost:.2f}")
    grand_pt += pt; grand_ct += ct
else:
    print("50-sample regen: no token data")

# 4. T1 original trajectories - check for old logs
import os
for name in ["regen_t3.log", "regen_t1.log", "teacher_gen.log", "regen.log"]:
    path = f"/root/autodl-tmp/logs/{name}"
    if os.path.exists(path):
        pt, ct, done = sum_tokens(path)
        if pt:
            cost = pt/1e6 * 1 + ct/1e6 * 4
            print(f"T1 trajectories ({name}): done={done}")
            print(f"  prompt={pt:,} completion={ct:,} -> ¥{cost:.2f}")
            grand_pt += pt; grand_ct += ct

print()
print(f"=== GRAND TOTAL ===")
print(f"Total prompt tokens:     {grand_pt:,}")
print(f"Total completion tokens: {grand_ct:,}")
print(f"Total cost: ¥{grand_pt/1e6 * 1 + grand_ct/1e6 * 4:.2f}")
print(f"  (input:  ¥{grand_pt/1e6:.2f})")
print(f"  (output: ¥{grand_ct/1e6 * 4:.2f})")

# Phase 3 estimate
print()
print("=== Phase 3 Ablation Regen Estimate ===")
# Phase 3: V1 (A2+A3+A4 regen), V2 (A3+A4), V3 (A4) - roughly 3x Phase 2 A2-A4 portion
# Phase 2 regenerates A1-A4 all 4 agents. Phase 3 V1 regens 3 agents (no A1), V2 regens 2, V3 regens 1
# Rough estimate: V1 ~= 75% of Phase 2, V2 ~= 50%, V3 ~= 25%
if grand_pt > 0:
    p2_total = grand_pt + grand_ct
    v1_est = p2_total * 0.75
    v2_est = p2_total * 0.50
    v3_est = p2_total * 0.25
    p3_est = v1_est + v2_est + v3_est
    # Off-peak pricing
    p3_cost = p3_est / 1e6 * 1 * 0.5 + p3_est / 1e6 * 4 * 0.5  # rough 50/50 input/output split
    print(f"Estimated Phase 3 tokens: ~{p3_est/1e6:.0f}M")
    print(f"Estimated Phase 3 cost (off-peak): ~¥{p3_cost:.0f}")
