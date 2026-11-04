#!/usr/bin/env python3
import re, os

def cost(pt, ct):
    return pt/1e6 * 1 + ct/1e6 * 4

print("=== API Cost Summary (deepseek-flash) ===")
print("Off-peak: input ¥1/M, output ¥4/M | Peak: input ¥2/M, output ¥8/M")
print()

grand_pt = 0
grand_ct = 0

# 1. T1 original - teacher_gen.log has cumulative pt/ct, take LAST line
with open("/root/autodl-tmp/teacher_gen.log") as f:
    lines = f.readlines()
last = lines[-1]
m = re.search(r"pt=(\d+) ct=(\d+)", last)
if m:
    pt, ct = int(m.group(1)), int(m.group(2))
    c = cost(pt, ct)
    print(f"T1 original (teacher_gen.log): {pt:,} + {ct:,} = ¥{c:.2f}")
    grand_pt += pt; grand_ct += ct

# 2. T1 rerun - t3_run.log / t3_run2.log cumulative too
for name in ["t3_run.log", "t3_run2.log"]:
    path = f"/root/autodl-tmp/{name}"
    if os.path.exists(path):
        with open(path) as f:
            lines = f.readlines()
        if lines:
            m = re.search(r"pt=(\d+) ct=(\d+)", lines[-1])
            if m:
                pt, ct = int(m.group(1)), int(m.group(2))
                c = cost(pt, ct)
                print(f"T1 {name}: {pt:,} + {ct:,} = ¥{c:.2f}")
                grand_pt += pt; grand_ct += ct

# 3. T1 val
path = "/root/autodl-tmp/teacher_val.log"
if os.path.exists(path):
    with open(path) as f:
        lines = f.readlines()
    if lines:
        m = re.search(r"pt=(\d+) ct=(\d+)", lines[-1])
        if m:
            pt, ct = int(m.group(1)), int(m.group(2))
            c = cost(pt, ct)
            print(f"T1 teacher_val: {pt:,} + {ct:,} = ¥{c:.2f}")
            grand_pt += pt; grand_ct += ct

# 4. Phase 2 regen - per-item pt/ct, sum all
pt_sum = 0; ct_sum = 0; max_done = 0
with open("/root/autodl-tmp/logs/regen_retrieval_full.log") as f:
    for line in f:
        m = re.search(r"pt=(\d+) ct=(\d+)", line)
        if m:
            pt_sum += int(m.group(1))
            ct_sum += int(m.group(2))
        m = re.search(r"done=(\d+)", line)
        if m:
            max_done = max(max_done, int(m.group(1)))

c = cost(pt_sum, ct_sum)
print(f"Phase 2 regen (log): done={max_done} {pt_sum:,} + {ct_sum:,} = ¥{c:.2f}")

# Extrapolate to actual
import subprocess
actual = int(subprocess.check_output("grep -c ok /root/autodl-tmp/teacher_trajectories_t3_retrieval.jsonl", shell=True).decode().strip())
if max_done > 0 and actual > max_done:
    ratio = actual / max_done
    ext_pt = int(pt_sum * ratio)
    ext_ct = int(ct_sum * ratio)
    ext_c = cost(ext_pt, ext_ct)
    print(f"  -> extrapolated to {actual}: {ext_pt:,} + {ext_ct:,} = ¥{ext_c:.2f}")
    grand_pt += ext_pt; grand_ct += ext_ct
else:
    grand_pt += pt_sum; grand_ct += ct_sum

# 5. 50-sample test
pt_sum = 0; ct_sum = 0
with open("/root/autodl-tmp/logs/regen_retrieval_50.log") as f:
    for line in f:
        m = re.search(r"pt=(\d+) ct=(\d+)", line)
        if m:
            pt_sum += int(m.group(1))
            ct_sum += int(m.group(2))
if pt_sum:
    c = cost(pt_sum, ct_sum)
    print(f"50-sample test: {pt_sum:,} + {ct_sum:,} = ¥{c:.2f}")
    grand_pt += pt_sum; grand_ct += ct_sum

# 6. Flagship evals (cumulative format)
for name in ["flagship_cot_run.log", "flagship_zs.log"]:
    path = f"/root/autodl-tmp/{name}"
    if os.path.exists(path):
        with open(path) as f:
            lines = f.readlines()
        if lines:
            m = re.search(r"pt=(\d+) ct=(\d+)", lines[-1])
            if m:
                pt, ct = int(m.group(1)), int(m.group(2))
                c = cost(pt, ct)
                print(f"{name}: {pt:,} + {ct:,} = ¥{c:.2f}")
                grand_pt += pt; grand_ct += ct

print()
print(f"=== GRAND TOTAL ===")
print(f"Prompt tokens:     ~{grand_pt:,}")
print(f"Completion tokens: ~{grand_ct:,}")
print(f"Total cost (off-peak): ¥{cost(grand_pt, grand_ct):.2f}")
print(f"If 20%% was peak: ¥{cost(grand_pt, grand_ct) * 1.3:.2f}")
print()
print("Note: Phase 2 extrapolated from log count to actual output count")
