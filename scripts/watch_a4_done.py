#!/usr/bin/env python
"""A4 训练完成 watcher：每 5 分钟轮询 final/adapter_model.safetensors。
found  -> 打印 A4_DONE 并退出 0
训练进程消失且 final/ 未出现 -> 打印 A4_PROC_GONE 并退出 1
"""
import os, time, subprocess, sys, glob

FINAL = "/root/autodl-tmp/adapters/A4_seed42/final/adapter_model.safetensors"
A4_DIR = "/root/autodl-tmp/adapters/A4_seed42"
INTERVAL = 300

def training_alive():
    r = subprocess.run(["pgrep", "-f", "train_qlora.py --agent A4"],
                       capture_output=True, text=True)
    return bool(r.stdout.strip())

while True:
    if os.path.exists(FINAL):
        print("===A4_DONE===", flush=True)
        for fp in sorted(glob.glob(A4_DIR + "/final/*")):
            st = os.stat(fp)
            print(f"  {os.path.basename(fp)}  {st.st_size} bytes", flush=True)
        sys.exit(0)
    if not training_alive():
        print("===A4_PROC_GONE_NO_FINAL===", flush=True)
        print("  checkpoints present:", flush=True)
        for d in sorted(glob.glob(A4_DIR + "/checkpoint-*")):
            print(f"    {os.path.basename(d)}", flush=True)
        sys.exit(1)
    ckpts = sorted(glob.glob(A4_DIR + "/checkpoint-*"))
    print(f"[{time.strftime('%H:%M:%S')}] still training; ckpts: "
          f"{' '.join(os.path.basename(c) for c in ckpts)}", flush=True)
    time.sleep(INTERVAL)
