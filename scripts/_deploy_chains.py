import os, signal, subprocess, time

BASE = "/root/autodl-tmp"
# 1. 换行符
for f in [f"{BASE}/scripts/eval_student_pipeline.py", f"{BASE}/scripts/ablation_wo_a4.py",
          f"{BASE}/_chain_combo_a4.sh", f"{BASE}/_chain_ablation.sh",
          f"{BASE}/_chain_retrain_check.sh", f"{BASE}/_chain_test_a4.sh"]:
    data = open(f, "rb").read().replace(b"\r\n", b"\n")
    open(f, "wb").write(data)

# 2. 编译校验
for f in [f"{BASE}/scripts/eval_student_pipeline.py", f"{BASE}/scripts/ablation_wo_a4.py"]:
    r = subprocess.run(["/root/autodl-tmp/envs/soup/bin/python", "-m", "py_compile", f])
    print("compile", f, r.returncode)

# 3. 杀旧 chain2/3（旧版，按脚本名匹配）
out = subprocess.run(["ps", "aux"], capture_output=True, text=True).stdout
killed = []
for line in out.splitlines():
    if ("_chain_combo_a4.sh" in line or "_chain_ablation.sh" in line
            or "_chain_retrain_check.sh" in line or "_chain_test_a4.sh" in line) \
            and "grep" not in line:
        pid = int(line.split()[1])
        if pid != os.getpid():
            try:
                os.kill(pid, signal.SIGTERM)
                killed.append(pid)
            except ProcessLookupError:
                pass
print("killed old chains:", killed)
time.sleep(2)

# 4. 启动 4 个新 chain
pids = {}
for name in ["_chain_combo_a4.sh", "_chain_ablation.sh",
             "_chain_retrain_check.sh", "_chain_test_a4.sh"]:
    p = subprocess.Popen(["bash", f"{BASE}/{name}"],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         start_new_session=True)
    pids[name] = p.pid
print("started:", pids)
time.sleep(2)

out2 = subprocess.run(["ps", "-o", "pid,etime,cmd", "-C", "bash"],
                      capture_output=True, text=True).stdout
for line in out2.splitlines():
    if "_chain" in line:
        print(line)
