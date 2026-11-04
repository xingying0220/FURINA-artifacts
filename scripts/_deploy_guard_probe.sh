#!/bin/bash
# 校验上传 + 构建 guard 缓存 + 挂探测链
BASE=/root/autodl-tmp
PY=$BASE/envs/soup/bin/python
echo "=== py_compile ==="
$PY -m py_compile $BASE/scripts/eval_student_pipeline.py && echo "eval OK"
$PY -m py_compile $BASE/scripts/_make_guard_cache.py && echo "guard OK"
$PY -m py_compile $BASE/scripts/_a2_probe_metrics.py && echo "probe_metrics OK"
echo "=== bash -n ==="
bash -n $BASE/_chain_retrain_check.sh && echo "retrain_check OK"
bash -n $BASE/scripts/_chain_a2probe.sh && echo "a2probe OK"
echo "=== prompt file ==="
wc -c $BASE/prompts/a2_examiner_v2_quote_first.txt
echo "=== build guard cache now (CPU) ==="
$PY $BASE/scripts/_make_guard_cache.py
echo "=== launch a2probe chain (nohup) ==="
cd $BASE
nohup bash $BASE/scripts/_chain_a2probe.sh > /dev/null 2>&1 &
echo "a2probe PID: $!"
sleep 2
tail -2 $BASE/chain_a2probe.log
