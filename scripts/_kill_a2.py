import subprocess, signal, os, time

out = subprocess.run(["ps", "aux"], capture_output=True, text=True).stdout
pids = []
for line in out.splitlines():
    if "train_qlora" in line and "A2_v2" in line and "grep" not in line:
        pid = int(line.split()[1])
        pids.append(pid)

for pid in pids:
    os.kill(pid, signal.SIGTERM)
    print("killed", pid)

time.sleep(3)
out2 = subprocess.run(["ps", "aux"], capture_output=True, text=True).stdout
left = [l for l in out2.splitlines() if "train_qlora" in l and "grep" not in l]
print("remaining train_qlora procs:", len(left))
