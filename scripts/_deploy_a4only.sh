#!/bin/bash
# 部署: 校验4个新脚本 -> 杀旧a2probe watcher -> 启动 a4only + a2probe_v2 watcher
BASE=/root/autodl-tmp
S=$BASE/scripts
echo "=== 1. files arrived ==="
ls -la $S/_chain_a4only.sh $S/_chain_a2probe_v2.sh $S/_stats_suite.py $S/_seg_now.py

echo "=== 2. syntax checks ==="
bash -n $S/_chain_a4only.sh && echo "a4only.sh OK"
bash -n $S/_chain_a2probe_v2.sh && echo "a2probe_v2.sh OK"
$BASE/envs/soup/bin/python -m py_compile $S/_stats_suite.py && echo "stats_suite.py OK"
$BASE/envs/soup/bin/python -m py_compile $S/_seg_now.py && echo "seg_now.py OK"

echo "=== 3. old watchers before kill ==="
ps aux | grep -E "chain_a2probe|chain_a5_last" | grep -v grep

echo "=== 4. kill a2probe v1 watcher ==="
pkill -f "_chain_a2probe.sh" && echo "killed v1" || echo "no v1 process"
sleep 1

echo "=== 5. launch watchers ==="
cd $BASE
nohup bash $S/_chain_a4only.sh > /dev/null 2>&1 &
echo "a4only watcher pid=$!"
nohup bash $S/_chain_a2probe_v2.sh > /dev/null 2>&1 &
echo "a2probe_v2 watcher pid=$!"
sleep 2
ps aux | grep -E "_chain_a4only|_chain_a2probe_v2|_chain_a5_last" | grep -v grep

echo "=== 6. watcher logs ==="
cat $BASE/chain_a4only.log 2>/dev/null
cat $BASE/chain_a2probe.log 2>/dev/null
echo "=== deploy done ==="
