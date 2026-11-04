#!/bin/bash
echo "== cgroup v2 cpu.max =="
cat /sys/fs/cgroup/cpu.max 2>/dev/null
echo "== cgroup v1 quota/period =="
cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us 2>/dev/null
cat /sys/fs/cgroup/cpu/cpu.cfs_period_us 2>/dev/null
echo "== throttling stats (v2) =="
cat /sys/fs/cgroup/cpu.stat 2>/dev/null
echo "== throttling stats (v1) =="
cat /sys/fs/cgroup/cpu/cpu.stat 2>/dev/null
echo "== cpuset =="
cat /sys/fs/cgroup/cpuset.cpus 2>/dev/null || cat /sys/fs/cgroup/cpuset/cpuset.cpus 2>/dev/null
echo "== sched throttling of eval proc =="
grep -E 'nr_throttled|throttled_usec' /proc/$(pgrep -f 'eval_student_pipeline.py --tag cv' | head -1)/sched 2>/dev/null | head
echo "== engine core state =="
EC=$(pgrep -f 'EngineCore' | head -1)
ps -o pid,ni,%cpu,stat,wchan:30,cmd -p $EC
echo "== eval log last line timestamp vs now =="
tail -c 300 /root/autodl-tmp/ablation/eval_cv_a4only.log | tr '\r' '\n' | tail -2
date
