#!/usr/bin/env python3
import re, os, subprocess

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
        return 0, 0, 0
    return total_pt, total_ct, max_done

def cost(pt, ct):
    return pt/1e6 * 1 + ct/1e6 * 4

print("=== API Cost Summary (deepseek-flash) ===")
print("Off-peak: input ¥1/M, output ¥4/M | Peak: input ¥2/M, output ¥8/M")
print()

grand_pt = 0
grand_ct = 0

logs = [
    ("T1 original", "/root/autodl-tmp/teacher_gen.log"),
    ("T1 rerun", "/root/autodl-tmp/t3_run.log"),
    ("T1 rerun2", "/root/autodl-tmp/t3_run2.log"),
    ("T1 val", "/root/autodl-tmp/teacher_val.log"),
    ("Phase 2 regen", "/root/autodl-tmp/logs/regen_retrieval_full.log"),
    ("50-sample", "/root/autodl-tmp/logs/regen_retrieval_50.log"),
    ("Cron regen", "/root/autodl-tmp/logs/regen_cron.log"),
    ("Flagship CoT", "/root/autodl-tmp/flagship_cot_run.log"),
    ("Flagship ZS", "/root/autodl-tmp/flagship_zs.log"),
]

for name, path in logs:
    pt, ct, done = sum_tokens(path)
    if pt > 0:
        c = cost(pt, ct)
        print(f"{name}: done={done} pt={pt:,} ct={ct:,} -> ¥{c:.2f}")
        grand_pt += pt
        grand_ct += ct

# Extrapolate Phase 2
actual = int(subprocess.check_output("grep -c ok /root/autodl-tmp/teacher_trajectories_t3_retrieval.jsonl", shell=True).decode().strip())
pt, ct, done = sum_tokens("/root/autodl-tmp/logs/regen_retrieval_full.log")
if done > 0 and actual > done:
    ratio = actual / done
    extra_pt = int(pt * (ratio - 1))
    extra_ct = int(ct * (ratio - 1))
    extra_c = cost(extra_pt, extra_ct)
    print(f"Phase 2 extrapolated: +{actual - done} more done -> +¥{extra_c:.2f}")
    grand_pt += extra_pt
    grand_ct += extra_ct

print()
print(f"=== GRAND TOTAL ===")
print(f"Prompt tokens:     ~{grand_pt:,}")
print(f"Completion tokens: ~{grand_ct:,}")
print(f"Total cost (off-peak): ¥{cost(grand_pt, grand_ct):.2f}")
print(f"If 20% was peak: ¥{cost(grand_pt, grand_ct) * 1.3:.2f}")
